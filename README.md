# ml-from-scratch

Day 1 of a 16-week run at an AI/ML engineering internship. One push per day, even if it's ten lines.

## Day 1 — linear regression from scratch

Batch gradient descent on MSE, in NumPy, verified against a numerical gradient check and against sklearn's closed-form OLS.

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy scikit-learn
python linreg.py
```

Passing output ends with `matches sklearn`.

## Push pipeline (one-time)

```bash
git init
git add -A
git commit -m "day 1: linear regression from scratch"
gh repo create ml-from-scratch --public --source=. --push
# no gh? make the empty repo on github.com, then:
# git remote add origin https://github.com/agarwaladarshcoding-maker/ml-from-scratch.git
# git branch -M main && git push -u origin main
```

Every day after this is `git add -A && git commit -m "day N: ..." && git push`.

## What I learned

- Batch gradient descent on MSE converges to the same solution as closed-form OLS when the learning rate is small enough and you run enough iterations.
- A numerical gradient check (finite differences on the loss) is a cheap way to catch a wrong analytical gradient before trusting the model.
