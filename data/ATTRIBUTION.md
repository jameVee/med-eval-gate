# Data attribution

`gold.jsonl` contains 40 question/answer pairs sampled from **MedQuAD** (Medical Question Answering Dataset):

> Asma Ben Abacha and Dina Demner-Fushman. "A Question-Entailment Approach to Question Answering." *BMC Bioinformatics* 20, 511 (2019). https://doi.org/10.1186/s12859-019-3119-4

- Original repository: https://github.com/abachaa/MedQuAD (CC BY 4.0)
- Copy used for sampling: https://huggingface.co/datasets/lavita/MedQuAD

Only answers from U.S. government sources are used: GHR, GARD, NIDDK, NINDS, NHLBI, CancerGov, CDC and NIHSeniorHealth. The MedlinePlus and A.D.A.M. subsets are excluded, because their answers were removed from MedQuAD for copyright reasons. Questions were lightly normalised (template artefacts such as "What is (are)" removed). The answers are unchanged apart from whitespace.

Sampling is reproducible: `evalgate build-dataset --n 40 --seed 7`. It is stratified over 10 question types, with one question per topic.

The content is for evaluating software, not for medical advice.
