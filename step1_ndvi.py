# %%
import pandas as pd
import matplotlib.pyplot as plt



# %%



# %%
# 1. Define the Forest Area (Mulshi/Tamhini Ghat, Pune)
point = ee.Geometry.Point([73.42, 18.45])
# Create a 500-meter buffer around the point to analyze a small forest patch
roi = point.buffer(500)



# %%



