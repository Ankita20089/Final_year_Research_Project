#!/usr/bin/env python
# coding: utf-8

# In[1]:


import ee


# In[1]:


import ee
import geemap

print(ee.__version__)


# In[2]:


ee.Authenticate()


# In[3]:


ee.Initialize(project='tree-monitor-project-494706') 

print("Successfully connected to the satellite engine!")


# In[ ]:


get_ipython().run_line_magic('pip', 'install geemap ee notebook')


# In[4]:


import pandas as pd
import matplotlib.pyplot as plt


# In[5]:


# 1. Define the Forest Area (Mulshi/Tamhini Ghat, Pune)
point = ee.Geometry.Point([73.42, 18.45])
# Create a 500-meter buffer around the point to analyze a small forest patch
roi = point.buffer(500)


# In[6]:


# 2. Function to calculate NDVI and add it as a property
def add_ndvi(image):
    ndvi = image.normalizedDifference(['B8', 'B4']).rename('NDVI')
    return image.addBands(ndvi)


# In[7]:


# 3. Load the Collection (2021 to 2026)
collection = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(roi)
    .filterDate('2021-01-01', '2026-04-01')
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 10))
    .map(add_ndvi))


# In[8]:


# 4. Extract Mean NDVI over time
def extract_mean(image):
    mean_val = image.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=roi,
        scale=10
    ).get('NDVI')
    return ee.Feature(None, {
        'date': image.date().format('YYYY-MM-dd'),
        'ndvi': mean_val
    })


# In[9]:


# Convert the collection to a list of features
data_features = collection.map(extract_mean).getInfo()['features']



# In[10]:


# 5. Convert to Pandas DataFrame for Analysis
df = pd.DataFrame([f['properties'] for f in data_features])
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date')



# In[11]:


print("Data Extracted! Here are the first few rows:")
print(df.head())


# In[12]:


plt.figure(figsize=(12, 6))
plt.plot(df['date'], df['ndvi'], marker='o', color='forestgreen', linestyle='-')
plt.title('Forest Health Trend (NDVI) - Pune (2021-2026)')
plt.xlabel('Year')
plt.ylabel('NDVI (Health Index)')
plt.grid(True, alpha=0.3)
plt.show()


# In[14]:


ee.Initialize()



# In[15]:


# 1. Define your area of interest (AOI) - using your coordinates
aoi = ee.Geometry.Point([73.42, 18.45]).buffer(5000).bounds()



# In[16]:


# 2. Define the s2_collection (Sentinel-2)
s2_collection = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(aoi)
    .filterDate('2023-01-01', '2023-12-31')
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 10))
    .median()
    .clip(aoi))



# In[17]:


# 3. Calculate NDVI (Required for your 'ndvi' layer)
# Formula: (NIR - Red) / (NIR + Red) -> For S2: (B8 - B4) / (B8 + B4)
ndvi = s2_collection.normalizedDifference(['B8', 'B4']).rename('NDVI')



# In[18]:


# 4. Create the Map
Map = geemap.Map(center=[18.45, 73.42], zoom=12)



# In[19]:


# 5. Set visualization parameters
ndvi_params = {
    'min': 0,
    'max': 1,
    'palette': ['red', 'yellow', 'green']
}



# In[26]:


import ee
import geemap

# 1. Initialize with your specific project ID (from your previous error)
try:
    ee.Initialize(project='tree-monitor-project-494706')
except Exception as e:
    ee.Authenticate()
    ee.Initialize(project='tree-monitor-project-494706')

# 2. Define your AOI (Pune area coordinates from your context)
aoi = ee.Geometry.Point([73.82400, 18.55615]).buffer(5000).bounds()

# 3. Create the collection (Defining the missing variables)
s2_collection = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(aoi)
    .filterDate('2023-01-01', '2023-12-31')
    .median()
    .clip(aoi))

# 4. Calculate NDVI
ndvi = s2_collection.normalizedDifference(['B8', 'B4']).rename('NDVI')

# 5. Create Map
Map = geemap.Map()
Map.centerObject(aoi, 12)

# 6. Add layers (Your original code)
ndvi_params = {'min': 0, 'max': 1, 'palette': ['red', 'yellow', 'green']}

Map.addLayer(s2_collection, {'bands': ['B4', 'B3', 'B2'], 'max': 3000}, 'Natural Color')
Map.addLayer(ndvi, ndvi_params, 'NDVI (Forest Health)')

Map


# In[ ]:





# In[ ]:




