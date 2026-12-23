# Trained models

The [complete packages](https://github.com/Mars0418/SCOPE/releases/latest) contain the source, configurations, EgoBody-10 builder and all 20 scorer checkpoints. GitHub’s automatic source archives contain code and assets only. Raw images require [separate encoders](preparation.md).

Choose the held-out **test** scene for MVGT. All models use the checkpoint with the lowest validation loss. The names below are also Python model keys. Save files with their original names in the checkpoints directory or use the CLI. For a private repository, authenticate GitHub CLI with an account that has access.

~~~bash
scope-download --dataset mvgt --fold Commons --seed 42
scope-download --dataset egobody --seed 43
scope-download --dataset egobody-to-mvgt --fold Lab
scope-download --dataset all
~~~

~~~python
from scope import load_pretrained

model = load_pretrained("gfie-official-42", device="cpu")
~~~

Each download is checked against the [SHA-256 index](../scope/weights.json). The loader checks local files before accessing GitHub. Use [prepared tensors](inputs.md) in the same coordinate system as the selected dataset.

## MVGT

| Split | Seed 42 | Seed 43 |
|:---|:---|:---|
| Commons | [mvgt-commons-42](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-mvgt-commons-42.pt) | [mvgt-commons-43](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-mvgt-commons-43.pt) |
| Kitchen | [mvgt-kitchen-42](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-mvgt-kitchen-42.pt) | [mvgt-kitchen-43](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-mvgt-kitchen-43.pt) |
| Lab | [mvgt-lab-42](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-mvgt-lab-42.pt) | [mvgt-lab-43](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-mvgt-lab-43.pt) |
| Shop | [mvgt-shop-42](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-mvgt-shop-42.pt) | [mvgt-shop-43](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-mvgt-shop-43.pt) |

## EgoBody-10

| Split | Seed 42 | Seed 43 |
|:---|:---|:---|
| wearer10 | [egobody-wearer10-42](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-egobody-wearer10-42.pt) | [egobody-wearer10-43](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-egobody-wearer10-43.pt) |

## GFIE

| Split | Seed 42 | Seed 43 |
|:---|:---|:---|
| official | [gfie-official-42](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-gfie-official-42.pt) | [gfie-official-43](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-gfie-official-43.pt) |

## Fine-tuning

Each model starts from the same-seed EgoBody-10 scorer and trains on the indicated MVGT fold.

| Split | Seed 42 | Seed 43 |
|:---|:---|:---|
| Commons | [egobody-to-mvgt-commons-42](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-egobody-to-mvgt-commons-42.pt) | [egobody-to-mvgt-commons-43](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-egobody-to-mvgt-commons-43.pt) |
| Kitchen | [egobody-to-mvgt-kitchen-42](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-egobody-to-mvgt-kitchen-42.pt) | [egobody-to-mvgt-kitchen-43](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-egobody-to-mvgt-kitchen-43.pt) |
| Lab | [egobody-to-mvgt-lab-42](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-egobody-to-mvgt-lab-42.pt) | [egobody-to-mvgt-lab-43](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-egobody-to-mvgt-lab-43.pt) |
| Shop | [egobody-to-mvgt-shop-42](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-egobody-to-mvgt-shop-42.pt) | [egobody-to-mvgt-shop-43](https://github.com/Mars0418/SCOPE/releases/latest/download/scope-egobody-to-mvgt-shop-43.pt) |
