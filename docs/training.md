# Training and evaluation

[Prepare](../data_prep/README.md) each split first. Run this Bash function from the repository root. Each run creates a new directory with a training history and a best_loss.pt checkpoint. Use the same seed and fold for training and evaluation. Set device to cpu for a small local check.

~~~bash
device=cuda
run_fold() {
    local dataset=$1 fold=$2 seed=$3 frames=$4
    local run="runs/$dataset/$fold/$seed"
    local args=(--config "configs/$dataset.yaml" --fold "$fold" --seed "$seed" --device "$device")
    scope-train "${args[@]}" --train "$frames/train" --val "$frames/val" --output "$run" || return 1
    scope-evaluate "${args[@]}" --frames "$frames/test" --checkpoint "$run/best_loss.pt" --paper > "$run/result.json"
}
~~~

## GFIE and EgoBody-10

~~~bash
for seed in 42 43; do
    run_fold gfie official "$seed" frames/gfie
    run_fold egobody wearer10 "$seed" frames/egobody
done
~~~

## MVGT and transfer from EgoBody-10

Prepare inputs separately for each held-out scene because the training statistics differ. Fine-tuning uses the same-seed EgoBody-10 [release checkpoint](models.md#egobody-10) and a new Adam optimizer.

~~~bash
for fold in Commons Kitchen Lab Shop; do
    for seed in 42 43; do
        run_fold mvgt "$fold" "$seed" "frames/mvgt/$fold"
        run_fold egobody-to-mvgt "$fold" "$seed" "frames/mvgt/$fold"
    done
done
~~~

## Aggregate results

For each protocol, combine the JSON rows after completing every seed and fold. For example:

~~~bash
cat runs/mvgt/*/*/result.json > runs/mvgt/results.jsonl
python scripts/aggregate.py configs/mvgt.yaml runs/mvgt/results.jsonl
~~~

For evaluation alone, substitute the matching downloaded scorer in the [evaluation command](evaluation.md). The training diagnostic reports centimeters; paper evaluation reports meters. The early stopping counter resets when either validation loss or distance improves. Checkpoint selection uses validation loss only.
