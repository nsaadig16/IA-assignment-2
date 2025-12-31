#!/bin/bash

mkdir -p out
rm -f out/bayesian.csv
output="out/bayesian.csv"

case $# in
0)
    iterations=1000
;;
1)
    iterations=$1
;;
*)
    echo "Too many arguments"
    exit 1
;;
esac

echo "Iterations:${iterations}"
echo "Starting..."
echo "iteration,score" >> ${output}

for i in $(seq 1 ${iterations})
do
    echo "$i/${iterations}"
    echo -n "$i," >> ${output}
    uv run python3 bayesian.py datasets/supervised/SMSSpamCollection.txt --seed $RANDOM --quiet >> ${output}
done
echo "Finished!"