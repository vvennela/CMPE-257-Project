set -e
cd "$(dirname "$0")"
source .venv/bin/activate

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

run_case() {
  python run_experiment.py --dataset "$dataset" --seed "$seed" \
    --run-tag post-presentation-report-study \
    --outdir runs/report-study --resume "$@"
}

for dataset in compas adult; do
  for seed in 0 1 2 3 4; do
    for trees in 1 5 10 50 100; do
      run_case --trees "$trees" --bagging false
    done
    for info in unknown known; do
      run_case --trees 10 --bagging true --bootstrap-info "$info"
    done
    for depth in 2 5; do
      run_case --trees 100 --bagging false --depth "$depth"
    done
    for leaf in 5 10; do
      run_case --trees 100 --bagging false --min-samples-leaf "$leaf"
    done
    for alpha in 0.005 0.02; do
      run_case --trees 100 --bagging false --ccp-alpha "$alpha"
    done
  done
done

find runs/report-study -name result.json | wc -l  