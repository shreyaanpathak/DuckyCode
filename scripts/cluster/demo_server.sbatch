#!/bin/bash
#SBATCH --job-name=duckycode
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/pathak.shr/logs/duckycode_server_%j.out
# DuckyCode demo server as a batch job, so it keeps running when your laptop disconnects.
# Pinned to H200 nodes: the only node type this setup is verified on (500 GB RAM, matching driver). Other GPU
# nodes either lack the memory for the model (~133 GB in the page cache) or cannot run this llama.cpp build.
#   submit:  sbatch /scratch/pathak.shr/demo_server.sbatch
#   ready:   grep "listening on" /scratch/pathak.shr/logs/duckycode_server_<jobid>.out
#   stop:    scancel <jobid>
module load cuda/12.8.0
# Run a private copy: bash reads a script from disk as it executes, so editing the original while a server is
# running would otherwise break that server.
SCRIPT=$(mktemp "${TMPDIR:-/tmp}/serve_duckycode.XXXXXX.sh")
cp /scratch/pathak.shr/serve_duckycode.sh "$SCRIPT"
exec bash "$SCRIPT"
