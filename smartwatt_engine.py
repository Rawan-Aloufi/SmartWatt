import subprocess
import sys
import os


def run_script(script_name):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    script_path = os.path.join(base_dir, script_name)

    print(f"\nRunning {script_name}...")
    result = subprocess.run([sys.executable, script_path])

    if result.returncode != 0:
        print(f"Error while running {script_name}")
        sys.exit(1)


def main():
    print("======================================")
    print("     SmartWatt Energy System Engine")
    print("======================================")

    run_script("prediction_arima.py")
    run_script("recommendation_engine.py")

    print("\nSystem execution completed successfully.")
    print("Check the outputs folder for final results.")


if __name__ == "__main__":
    main()