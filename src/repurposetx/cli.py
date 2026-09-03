"""CLI entrypoint for RepurposeTx drug-repositioning workflow."""
import os
from repurposetx.workflow import main as run_workflow

def main():
    os.environ.setdefault("USE_MOCK_DATA", "true")
    run_workflow()

if __name__ == "__main__":
    main()
