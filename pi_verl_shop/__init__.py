"""Pi + veRL + ShopSimulator integration package.

Supports two shopping agent paradigms:
1. Single-turn task mode (shop_reset + shop_act), migrated from pi-slime-shopsimulator.
2. Multi-turn user-interactive mode (shop_reset + ask_shopper + shop_act), implementing
   the original ShopSimulator three-party (Shopper + Agent + ShopEnv) protocol.
"""

__all__ = ["__version__"]
__version__ = "0.1.0"
