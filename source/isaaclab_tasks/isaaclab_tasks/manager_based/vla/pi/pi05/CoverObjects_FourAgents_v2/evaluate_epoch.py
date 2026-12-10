"""Load the common evaluator within the isolated OpenPI environment."""
from . import shared
from coverobjects_shared.evaluate_epoch import main

if __name__ == '__main__': main()
