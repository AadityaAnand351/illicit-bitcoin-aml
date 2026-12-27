# Bitcoin Illicit Transaction Detection

I built this project to learn graph neural networks on a real problem: finding Bitcoin transactions linked to crime. It uses the Elliptic dataset, where every transaction is a node and every payment between two transactions is an edge.

The question I wanted to answer was simple. Does knowing who paid whom help catch illicit transactions, compared with a normal model that looks at one transaction at a time?

The short answer is yes, but not in the way I expected. The GNNs lost to a plain random forest on their own. What worked was giving the random forest the GNN's prediction as one extra feature. That hybrid reached an illicit F1 of 0.818 and raised about 70% fewer false alarms than the forest alone. Then a dark market shut down partway through the test period, and every model I trained stopped working.

![Illicit F1 for each test time step](outputs/stage5_f1_over_time.png)

## Results

All scores are for the illicit class on the test period (time steps 35 to 49), averaged over 5 random seeds.

Trained on steps 1 to 29:

| Model | Precision | Recall | F1 |
|---|---|---|---|
| GCN | 0.705 | 0.450 | 0.548 |
| GraphSAGE | 0.586 | 0.566 | 0.574 |
| Hybrid, first attempt | 0.657 | 0.511 | 0.574 |
| Random forest | 0.803 | 0.720 | 0.759 |
| Hybrid, fixed (follow-up) | 0.861 | 0.720 | **0.784** |

Trained on steps 1 to 34 (follow-up):

| Model | Precision | Recall | F1 |
|---|---|---|---|
| GraphSAGE | 0.800 | 0.565 | 0.662 |
| Random forest | 0.838 | 0.724 | 0.777 |
| Hybrid, fixed | 0.946 | 0.721 | **0.818** |

The rows marked as follow-up were run after I had already seen the first test scores, so read them with a bit more caution than the rest. There is more on this under [Limitations](#limitations).

## The data

The [Elliptic dataset](https://arxiv.org/abs/1908.02591) has 203,769 transactions, 234,355 payments and 165 anonymised features per transaction. It is split into 49 time steps, spaced roughly two weeks apart.

| Label | Transactions |
|---|---|
| Illicit | 4,545 |
| Licit | 42,019 |
| Unknown | 157,205 |

![Illicit and licit counts per time step](outputs/stage1_counts.png)

A few things I found while exploring it that shaped the rest of the project:

- Only about 10% of labelled transactions are illicit. A model that always answers "licit" would be about 90% accurate and catch nobody, so I score everything on illicit precision, recall and F1.
- No payment crosses from one time step to another. The graph is really 49 separate graphs, which means test transactions cannot leak information into training through the edges.
- Illicit transactions drop from 239 in step 42 to 24 in step 43, when the dark market closed. Steps 43 to 49 contain only 169 between them.

## How I set it up

**Splitting by time.** I train on steps 1 to 29, validate on 30 to 34 and test on 35 to 49. A random split would let the model study the same period it is tested on, which is not how fraud detection works in practice.

**Unknown transactions.** They stay in the graph because they still show how money moved, but they are never used in the loss or the metrics.

**Choosing settings.** Every setting was picked on validation F1. The test steps were never used for tuning.

**Random forest.** 300 trees on the 165 features, with 8 combinations of settings compared on validation.

**GNNs.** Two layers of GraphSAGE or GCN with 128 hidden units, followed by a linear layer with 2 outputs. I used a class-weighted loss, early stopping on validation F1, features scaled using the training period only, and edges in both directions so that a transaction can learn from both its payers and its payees.

## What I learned

### The random forest is hard to beat

It beat both GNNs comfortably, 0.759 against 0.574 and 0.548. Part of the reason is probably that some of the 165 features already summarise a transaction's neighbours, so the forest gets some graph information for free.

### My first hybrid failed, and the reason was interesting

I took the 128-number embeddings from GraphSAGE, added them to the original features and trained a random forest on all of it. The result was 0.574, exactly what GraphSAGE scored on its own.

The feature importances gave it away: after rounding, 100% of the importance was on the embeddings. GraphSAGE had been trained on the same transactions I was now using to train the forest, so its embeddings looked far more reliable there than they really were. The forest trusted them completely and ignored everything else.

The fix was to use out-of-fold predictions. I split the training steps into 5 blocks and had each block scored by a GNN trained on the other 4. The forest then gets the 165 original features plus that one probability. The importance on the GNN dropped to about 25% and F1 went from 0.574 to 0.784 on the same training steps.

The hybrid does not catch more criminals than the forest. Recall is almost identical. What it does is make fewer bad accusations: with the 1 to 34 training data, false alarms fell from about 150 to about 45.

### Newer data helped more than a better architecture

I tried 8 variations of GraphSAGE with a skip connection, layer normalisation and a lower learning rate, compared across three validation periods. They all landed between 0.851 and 0.859, and the winner scored 0.572 on test, no better than the original.

Retraining that same model on steps 1 to 34 instead of 1 to 29 took it to 0.662.

### Everything breaks after the shutdown

This is the result I would point to first. For the models trained on steps 1 to 34:

| Model | F1, steps 35 to 42 | F1, steps 43 to 49 |
|---|---|---|
| GraphSAGE | 0.752 | 0.017 |
| Random forest | 0.882 | 0.024 |
| Hybrid | 0.904 | 0.032 |

Out of 169 illicit transactions after the shutdown, no model catches more than about 3. The overall F1 of 0.818 is really an average of "very good" and "useless", and I would not have noticed without scoring each time step separately. A model like this would need fresh labels and regular retraining to be of any use in production.

## Following the money

The last step takes the hybrid's flags and follows the payments from one flagged transaction to the next.

![A chain of flagged transactions](outputs/stage6_chain.png)

This chain is from step 42. Colour and shape show the true label, and a dark outline means the model flagged it. The first three transactions really are illicit. The fourth has no label, but 25 transactions pay into it, including at least five known illicit ones, and the dataset shows no payments going out. It could be a collection point. It could also be an ordinary service that receives a lot of payments, so I would call it a lead and nothing more.

The chain was selected for having the most labelled transactions, without looking at whether those labels were illicit or licit. The drawing shows at most four neighbours per transaction and puts flagged ones first, so it is not a representative sample of the surroundings.

## Running it

I ran everything on Google Colab with a T4 GPU. It also works on a CPU, but the GNN stages will be slow. The dataset downloads itself the first time you run a script.

```bash
pip install -r requirements.txt
```

On Colab, `pip install torch_geometric` is enough since the rest is already there.

Run the scripts in this order, because the later ones read files saved by the earlier ones:

```bash
python stage1_explore.py
python stage2_baseline.py
python stage3_gnn.py
python stage4_hybrid.py
python stage3b_gnn.py
python stage4b_hybrid.py
python stage5_f1_over_time.py
python stage6_trace_chain.py
```

| File | What it does |
|---|---|
| `common.py` | Loads the data, restores the time steps and builds the splits |
| `stage1_explore.py` | Counts illicit and licit transactions per time step |
| `stage2_baseline.py` | Random forest baseline |
| `stage3_gnn.py` | GraphSAGE and GCN |
| `stage3b_gnn.py` | GraphSAGE variations, and retraining on steps 1 to 34 |
| `stage4_hybrid.py` | First hybrid, using embeddings |
| `stage4b_hybrid.py` | Fixed hybrid, using out-of-fold predictions |
| `stage5_f1_over_time.py` | F1 for each test step, and before and after the shutdown |
| `stage6_trace_chain.py` | Finds and draws a chain of flagged transactions |

Plots, scores and saved predictions all go to `outputs/`. Exact numbers may shift slightly between runs because some GPU operations are not fully deterministic.

One thing to know if you use this dataset through PyTorch Geometric: the loader drops the time step column and its built-in split has no validation set. `common.py` reads the time step back from the raw CSV and builds its own masks.

## Limitations

- The stage 3b and 4b experiments came after I had seen the first test scores. The models never saw the test labels, but my choice of what to try next was influenced by those scores, so 0.818 may be slightly optimistic.
- Validation did not predict the hybrid's advantage. There it scored 0.969 against 0.971 for the forest, so going by validation alone I would have kept the forest.
- The validation period is lopsided. 342 of its 591 illicit transactions come from step 32.
- Averaging over 5 seeds only measures randomness in training. It says nothing about how the models would do in a different time period.
- The best model also flags 4,403 unlabelled transactions in the test period. There is no way to check those, and the precision on labelled data may not carry over to them.
- The features are anonymised, so this cannot be used to score new Bitcoin transactions.

## Reference

M. Weber et al., [Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics](https://arxiv.org/abs/1908.02591), 2019.
