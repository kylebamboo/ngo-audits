#!/bin/sh
set -eu

cd "$(dirname "$0")"

for topic in \
  fluoride \
  food-ingredient-safety \
  adhd-origins \
  mammograms-and-bone-density-tests \
  menopause-and-hrt \
  vitamins-a-and-d \
  diabetes-and-metformin \
  gabapentin-overprescribing
do
  proof="$topic/Proof.lean"
  printf 'Checking %s\n' "$proof"
  lean "$proof"
done
