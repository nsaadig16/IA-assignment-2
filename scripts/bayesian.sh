#!/bin/bash

for i in {1..20}
do
    uv run python3 bayesian.py datasets/supervised/SMSSpamCollection.txt --seed $RANDOM
    echo ""
done