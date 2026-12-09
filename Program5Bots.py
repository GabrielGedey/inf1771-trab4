#!/usr/bin/env python

"""Main file for running five bots."""

import time

from Bot import Bot


if __name__ == "__main__":
    bot_configs = [
        ("BotTeste1", (255, 0, 0)),
        ("BotTeste2", (0, 255, 0)),
        ("BotTeste3", (0, 0, 255)),
        ("BotTeste4", (255, 255, 0)),
        ("BotTeste5", (255, 0, 255)),
    ]
    bots = []

    try:
        for name, color in bot_configs:
            bots.append(Bot(name=name, botcolor=color))

        while any(bot.running for bot in bots):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for bot in bots:
            bot.stop()
