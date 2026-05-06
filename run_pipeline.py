#!/usr/bin/env python3
"""
CCTI Pipeline Orchestrator
==========================
Executes the CTI curation pipeline sequentially. 
Includes error trapping, execution timing, and CLI arguments for selective runs.

Usage:
    python run_pipeline.py                  # Run everything end-to-end
    python run_pipeline.py --skip format    # Run everything except formatting
    python run_pipeline.py --only ingest    # Run ONLY the vector db ingestion
"""

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

# --- Configuration & Paths ---
# Dynamically resolve the absolute path to the CCTI root directory
BASE_DIR = Path(__file__).resolve().parent

# Define the pipeline sequence. 
# Dictionary keys act as the ID for CLI arguments.
PIPELINE_STEPS = {
    "filter": {
        "name": "1. Noise Reduction (cti_filter.py)",
        "cmd": ["python", str(BASE_DIR / "filtering" / "cti_filter.py")]
    },
    "format": {
        "name": "2. Data Formatting (cti_data_formatting.py)",
        "cmd": ["python", str(BASE_DIR / "ner" / "cti_data_formatting.py")]
    },
    "ner": {
        "name": "3. NER Extraction (ner_cti.py)",
        "cmd": ["python", str(BASE_DIR / "ner" / "ner_cti.py")]
    },
    "normalise": {
        "name": "4. Technique Normalisation (normalise_techniques.py)",
        "cmd": ["python", str(BASE_DIR / "normalise_techniques.py")]
    },
    "evaluate": {
        "name": "5. Engine Evaluation (evaluation.py)",
        "cmd": ["python", str(BASE_DIR / "evaluation.py")]
    },
    "stix_gen": {
        "name": "6. STIX Bundle Generation (stix_generator.py)",
        "cmd": ["python", str(BASE_DIR / "stix_generator.py")]
    },
    "recommend": {
        "name": "7. Batch Recommendation Generation (recommendation_engine.py)",
        "cmd": ["python", str(BASE_DIR / "recommendation_engine.py"), "--all"]
    },
    "ingest": {
        "name": "8. Dual-Source Data Ingestion (data_ingestor.py)",
        "cmd": ["python", str(BASE_DIR / "cti_microservice_v1/data_ingestor.py")]
    }
}

# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format="\n%(asctime)s [ORCHESTRATOR] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("CTI_Pipeline")


def run_step(step_id: str, step_info: dict) -> bool:
    """Executes a single step, streams output directly to console, and traps errors."""
    name = step_info["name"]
    cmd = step_info["cmd"]
    script_path = Path(cmd[1])

    logger.info(f"STARTING: {name}")
    print("-" * 60)

    # Pre-flight check: Ensure the script actually exists
    if not script_path.exists():
        logger.error(f"FILE NOT FOUND: Cannot locate script at {script_path}")
        return False

    start_time = time.time()
    try:
        # check=True forces an exception if the script fails (returns non-zero exit code).
        # We omit capture_output=True so the underlying scripts print their own progress bars/logs live.
        subprocess.run(cmd, check=True, cwd=BASE_DIR)
        
        elapsed = time.time() - start_time
        print("-" * 60)
        logger.info(f"SUCCESS: {name} completed in {elapsed:.2f}s.")
        return True

    except subprocess.CalledProcessError as e:
        print("-" * 60)
        logger.error(f"CRITICAL FAILURE: {name} crashed with exit code {e.returncode}.")
        return False
    except KeyboardInterrupt:
        print("-" * 60)
        logger.warning("Pipeline manually interrupted by user.")
        sys.exit(130)


def main():
    parser = argparse.ArgumentParser(description="Run the CCTI Curation Pipeline end-to-end.")
    parser.add_argument("--skip", nargs="+", choices=PIPELINE_STEPS.keys(), help="Skip specific steps by ID")
    parser.add_argument("--only", nargs="+", choices=PIPELINE_STEPS.keys(), help="Run ONLY specific steps by ID")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  CCTI MASTER PIPELINE ORCHESTRATOR")
    print("=" * 60)

    # Determine which steps to run based on CLI arguments
    steps_to_run = list(PIPELINE_STEPS.keys())
    if args.only:
        steps_to_run = args.only
    elif args.skip:
        steps_to_run = [s for s in steps_to_run if s not in args.skip]

    if not steps_to_run:
        logger.warning("No steps selected to run. Exiting.")
        sys.exit(0)

    logger.info(f"Execution Plan: {', '.join(steps_to_run)}")
    
    total_start = time.time()
    
    # Execute the sequence
    for step_id in steps_to_run:
        success = run_step(step_id, PIPELINE_STEPS[step_id])
        if not success:
            logger.error(f"PIPELINE HALTED. Fix the error in '{step_id}' and rerun.")
            sys.exit(1)

    total_elapsed = time.time() - total_start
    print("\n" + "=" * 60)
    logger.info(f"PIPELINE COMPLETE. All targeted steps succeeded in {total_elapsed:.2f}s.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()