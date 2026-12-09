# Word decoder and dashboard

Decode which word a listener heard from MEG, then play the story back word by word with the decoded
word next to the brain signals.

## Results (12 subjects, 01-12, all four stories)

| Setting | Top-10 accuracy, balanced over word types | Chance |
|---|---|---|
| Single trial (one listener, one hearing) | 4.6% | 4% |
| Averaged over all 22 recordings of each word | **7.0%** (permutation p = 0.001) | 4% |

Phonemes (5 subjects: 01, 03, 04, 05, 06; shrinkage LDA, 0-0.5 s, leave-one-story-out):

| Target | Single trial (mean of subjects) | Averaged over recordings | Chance |
|---|---|---|---|
| Phoneme identity (39 classes), balanced accuracy | 3.4% | **5.1%** | 2.6% |
| Voicing, ROC AUC | 0.57 | **0.69** | 0.50 |
| Manner (6 classes), balanced accuracy | 19.5% | | 16.7% |

Identity and voicing are above chance in 5/5 subjects (permutation p < 0.05). Phoneme information
peaks around 0.15-0.3 s and fades by 0.5 s, while word meaning stays decodable longer.

Word meaning becomes decodable about 0.15 s after word onset and peaks at about 0.3 s. Accuracy rises
with the number of recordings averaged per word. This meets the proposal's ridge target (>= 5%).

## Run

```bash
pip install -r requirements.txt
# 1. word epochs for some subjects (from the team's Hugging Face dataset or preprocessing/epoch_meg_masc.py)
hf download neelnair6/meg-masc-epochs --repo-type dataset --include "sub-0[1-9]/*words*" "sub-1[0-2]/*words*" "epochs_info.json" --local-dir epochs
# 2. GloVe vectors (gensim format)
hf download fse/glove-wiki-gigaword-100 --local-dir glove
# 3. decoder: leave-one-story-out ridge per subject, metrics + predictions (about 10 min on 4 CPUs)
python decoding/word_decoder.py --epochs-dir epochs --subjects 01 02 03 04 05 06 07 08 09 10 11 12 \
    --glove glove/glove-wiki-gigaword-100.model --out results/words
# 3b. phoneme decoder (phoneme epochs are ~4 GB per session; binned features are cached)
python decoding/phoneme_decoder.py --epochs-dir epochs --subjects 01 03 04 05 06 --cache-dir cache/phonemes --out results/phonemes
# 4. package one story (task 0 = lw1) for the dashboard
cd dataset && unzip -o MEG-MASC_sample.zip && cd ..
python dashboard/build_bundle.py --epochs-dir epochs --results results/words \
    --sample-fif dataset/MEG-MASC_sample/sub-01_ses-0_task-0_crop-22s-42s_meg.fif --task 0 --phoneme-results results/phonemes
# 5. dashboard at http://127.0.0.1:8050
python dashboard/app.py --bundle results/words/dashboard
# optional: one self-contained HTML file, no server
python dashboard/export_static.py --bundle results/words/dashboard --out dashboard_static.html
```

## What the dashboard shows

- Heard word, decoded word (top-1) and the top-10 list with similarities.
- MEG traces around the word for the 14 most responsive sensors: average over listeners and one listener.
- Sensor map at a chosen time, and global field power.
- When word meaning is decodable (time-resolved decoding) and how averaging listeners helps.
- A running transcript with heard and decoded words.
