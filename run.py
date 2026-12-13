import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent/'src'))
from creditrisk.pipeline import run

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/default.json')
    parser.add_argument('--output',default='outputs')
    parser.add_argument('--skip-shap',action='store_true')
    args=parser.parse_args()
    result=run(json.loads(Path(args.config).read_text()),args.output,not args.skip_shap)
    print(json.dumps({'champion':result['champion'],'calibrated_test':result['champion_calibrated']},indent=2))
