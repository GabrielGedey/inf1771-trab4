"""AI/BehaviorTree.py: infraestrutura genérica (sem regras do jogo)."""


class Status:
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    RUNNING = "RUNNING"


class Node:
    name = ""

    def tick(self, context):
        raise NotImplementedError

    def reset(self):
        """Cancela estado interno (chamado quando um ramo é preemptado)."""

    def __repr__(self):
        return self.name or type(self).__name__


class Condition(Node):
    """Predicado sem produzir ação: SUCCESS se check() for verdadeiro."""

    def check(self, context) -> bool:
        raise NotImplementedError

    def tick(self, context):
        return Status.SUCCESS if self.check(context) else Status.FAILURE


class Action(Node):
    def run(self, context):
        raise NotImplementedError

    def tick(self, context):
        return self.run(context)


class _Composite(Node):
    """`memory=False` (padrão): reavalia desde o 1º filho a cada tick, de modo que
    ramos de segurança sempre preemptam a estratégia (o estado de navegação vive no
    Blackboard). `memory=True`: lembra o índice do filho em RUNNING (esboço da spec)."""

    def __init__(self, *children, memory: bool = False, name: str = ""):
        self.children = list(children)
        self.memory = memory
        self.index = 0
        self.name = name

    def reset(self):
        self.index = 0
        for c in self.children:
            c.reset()


class Sequence(_Composite):
    def tick(self, context):
        start = self.index if self.memory else 0
        for i in range(start, len(self.children)):
            result = self.children[i].tick(context)
            if result == Status.FAILURE:
                self.reset()
                return Status.FAILURE
            if result == Status.RUNNING:
                if self.memory:
                    self.index = i
                return Status.RUNNING
        self.index = 0
        return Status.SUCCESS


class Selector(_Composite):
    def tick(self, context):
        start = self.index if self.memory else 0
        for i in range(start, len(self.children)):
            result = self.children[i].tick(context)
            if result == Status.SUCCESS:
                self.index = 0
                return Status.SUCCESS
            if result == Status.RUNNING:
                if self.memory:
                    self.index = i
                return Status.RUNNING
        self.index = 0
        return Status.FAILURE


class Inverter(Node):
    def __init__(self, child):
        self.child = child

    def tick(self, context):
        r = self.child.tick(context)
        if r == Status.SUCCESS:
            return Status.FAILURE
        if r == Status.FAILURE:
            return Status.SUCCESS
        return r

    def reset(self):
        self.child.reset()


class Succeeder(Node):
    def __init__(self, child):
        self.child = child

    def tick(self, context):
        r = self.child.tick(context)
        return Status.RUNNING if r == Status.RUNNING else Status.SUCCESS

    def reset(self):
        self.child.reset()


class BehaviorTree:
    def __init__(self, root: Node):
        self.root = root

    def tick(self, context):
        return self.root.tick(context)
