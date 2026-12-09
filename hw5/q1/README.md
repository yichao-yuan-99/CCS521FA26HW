First execute
```python
python lime.py
python smoothgrad.py
```
These two generate the corresponding data

Then execute
```python
python plot_lime.py
python plot_lime_overlay.py
python plot_smoothgrad.py
python plot_smoothgrad_overlay.py
```
These generates the plot used in the report

And 
```python
python compare_ranks.py | tee results/correlations.txt
```
generates the kendall tau and Spearman rho used in problem 1.c

