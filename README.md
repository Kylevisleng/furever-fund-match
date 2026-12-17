# Furever Fund Match

**Portfolio giving for the shelter animals adopters scroll past.**
Kaggle *AI Fur Good* (PetFinder.my) entry — Budget Deployment track.

Donors give to the animal in the photo. In 14,993 real historical PetFinder.my
listings, **49.7%** of animals were still waiting after 31 days, and listings
with **zero photos** were slow to be adopted **72.4%** of the time. Furever
Fund Match predicts each animal's risk of being overlooked, then turns one
monthly donation into a diversified care portfolio across the most urgent
animals — urgency-weighted, capped at 40% per animal, balanced across species,
with a plain-language reason for every allocation.

## Live demo

Open `index.html` (single self-contained file, works offline) or the GitHub
Pages site for this repo.

**Test in 30 seconds:** move the monthly budget slider (RM30–300) and watch
the portfolio rebuild with exact totals; toggle Dogs/Cats or pick a state;
then use "Score a new listing" — an adult mixed-breed dog scores 87/100 with
0 photos and 74/100 with 6 photos. The full model ensemble runs in your
browser from a 59 KB JSON export; there is no server.

## Model

- Target: P(adopted after 31+ days or not in window), base rate 49.7%.
- 50/50 ensemble of L2 logistic regression (IRLS) and a pure-numpy histogram
  gradient boosting model (150 depth-2 trees); breed/colour smoothed target
  encoding (out-of-fold), interactions, description lexicon.
- 5-fold CV: **AUC 0.699**, PR-AUC 0.693, top-10% actual slow rate **81.6%**
  (1.64× base). **Grouped CV by rescuer** (unseen shelters): AUC **0.692**,
  top-10% 81.1%.
- Rescuer-history encoding was excluded on purpose: it does not generalise to
  unseen rescuers and would rank an animal by who listed it.
- Photo content is not used (only photo count): the Pawpularity starter set
  shares zero PetIDs with the adoption data, so it cannot be joined row-wise.

Code in `model/` (`train_urgency_v2.py`, `grouped_cv.py`) with results JSON.
Competition data is **not** redistributed here (competition-use licence);
download it from the Kaggle competition page and point the scripts at the
local copy.

## Honesty notes

- The official data has no donation or care-cost fields. Care-days use a
  labelled assumption (RM3/day, with RM2/RM5 sensitivity) — never presented
  as a real conversion rate or ROI.
- Demo animals are real historical listings, not live fundraising cases.
- The payment step in the demo is a labelled mock. Production design: one
  monthly payment into a pooled Care Fund, ledger allocations, batched
  payouts to verified shelters (avoids per-animal gateway fees).
- Estimated full-stack running cost at pilot scale: US$75–155/month
  (assumptions in the writeup), far under the US$500/month Budget
  Deployment bar; inference itself is ~US$0 (client-side).

## Licence

MIT — see `LICENSE`.
