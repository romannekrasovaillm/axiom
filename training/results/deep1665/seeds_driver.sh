#!/bin/bash
cd /home/roman/jev-slm/training/results/deep1665
./pipeline_seed.sh 2027
./pipeline_seed.sh 31337
date > seeds_driver.done
