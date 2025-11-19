"""
Master script to run all demonstrations and comparisons.
"""

import sys
import subprocess


def run_script(script_name: str, description: str):
    """Run a Python script and display its output."""
    print("\n" + "=" * 80)
    print(f"RUNNING: {description}")
    print("=" * 80)
    print()

    try:
        result = subprocess.run(
            [sys.executable, script_name],
            capture_output=True,
            text=True,
            timeout=30
        )

        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)

        if result.returncode != 0:
            print(f"Error: Script exited with code {result.returncode}")

    except subprocess.TimeoutExpired:
        print(f"Error: Script timed out after 30 seconds")
    except Exception as e:
        print(f"Error running script: {e}")

    print("\n" + "=" * 80)
    print("END OF DEMONSTRATION")
    print("=" * 80)


if __name__ == "__main__":
    print("=" * 80)
    print("ML FLIGHT DELAY PREDICTION: HIGH-CARDINALITY FEATURE DEMONSTRATIONS")
    print("=" * 80)

    scripts = [
        ("hashed_features.py", "Hashed Features Implementation"),
        ("embeddings.py", "Embeddings Implementation"),
        ("neural_network_example.py", "Neural Network with Embeddings"),
    ]

    for script_name, description in scripts:
        run_script(script_name, description)

    print("\n" + "=" * 80)
    print("ALL DEMONSTRATIONS COMPLETE")
    print("=" * 80)
    print("\nGenerated files:")
    print("  - hashed_features.py: Hashed feature implementation")
    print("  - embeddings.py: Embeddings implementation")
    print("  - neural_network_example.py: Complete NN example")
    print("  - analysis_report.md: Detailed written analysis")
    print("\nTo read the full analysis, view: analysis_report.md")
