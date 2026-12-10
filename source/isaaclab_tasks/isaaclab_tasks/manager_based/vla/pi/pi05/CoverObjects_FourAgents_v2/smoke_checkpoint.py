"""Run the shared smoke harness through this package's official PI serving path."""
from . import shared  # Register dependency-light GR00T contracts under an alias.
from coverobjects_shared.smoke_checkpoint import main


if __name__ == "__main__":
    main(backend="pi05")
