# Syndicated Fraud Taxonomy Report

Project: Deep Graph Network Analytics for Syndicated Fraud Detection

## 1. Data
Synthetic dataset: 500 accounts, 352 devices, 3,040 transactions. One fraud ring of 8 accounts was planted, so every result below can be checked against ground truth. Because the data is synthetic and has a single ring, these results show the method works. They do not prove it will work on real data.

## 2. Method
1. **Graph model**: accounts and devices as nodes. SENT edges carry amounts, USES edges link accounts to devices.
   The same graph is also loaded into Neo4j AuraDB (852 nodes, 3,540 relationships). In Neo4j the planted ring shows as 8 accounts joined by 40 SENT transfers (5 laps of 8).
2. **Network metrics**: degree, total amount moved, betweenness centrality.
3. **Community detection**: Louvain on the money-flow graph.
4. **Embeddings**: random-walk co-occurrence, PPMI and SVD (16 dimensions).
5. **PageRank**: amount-weighted PageRank, and Personalized PageRank seeded from known fraud.
6. **Cycle detection**: closed loops of large transfers (5,000 or more, length 4 to 10).
7. **Classifier**: XGBoost on embeddings and graph metrics, evaluated with 4-fold cross-validation.

## 3. Results
| Check | Result |
|---|---|
| Cycle detector | Flagged 8 accounts, all 8 real fraud accounts |
| Louvain communities | All 8 fraud accounts fell in one community (size 14, out of 11 communities) |
| Embedding similarity | Fraud to fraud 0.65, fraud to non-fraud 0.14 |
| Personalized PageRank (3 known fraud seeds) | The other 5 fraud accounts ranked 3, 4, 6, 7 and 8 out of 500 |
| XGBoost, cross-validated | ROC-AUC 0.94, average precision 0.88 |
| XGBoost top 8 scores | 7 of 8 are real fraud |

## 4. Structural signatures of the syndicate
**Signature A: circular money movement.** The ring passes money around a closed loop of 8 accounts, five times, in transfers of about 9,000 to 9,900. Normal transfers in this data are small (a typical account moves about 3,000 in total). Fraud accounts moved about 97,700 each.

**Signature B: shared devices.** Ring accounts log in from two shared devices. Fraud accounts averaged 3.25 other accounts on the same device, against 1.51 for normal accounts. Many normal accounts also share devices in this data, so this signal alone is noisy.

**Signature C: tight community.** The ring forms a dense cluster that community detection separates from the rest of the network.

## 5. Limitations
- Only 8 fraud accounts, so metrics move a lot with small changes.
- Fraud labels in this data come from the generator. Real fraud labels are late and noisy.
- Cycle detection used a fixed 5,000 threshold. Real launderers can split amounts to stay below a threshold.
- The analysis runs in NetworkX. Neo4j is used to store and visualise the graph, and the algorithms have not been moved into it. The dashboard and API run locally and are not deployed online.
- The classifier uses graph structure only. A real system would add transaction timing, account age and identity data.

## 6. Recommended next steps
1. Test on a public fraud dataset (for example PaySim or Elliptic).
2. Add several rings of different shapes (chains, stars, rings with decoys).
3. Add timing features, since ring transfers happen in bursts.
4. Replace the NumPy embeddings with Node2Vec or GraphSAGE and compare.