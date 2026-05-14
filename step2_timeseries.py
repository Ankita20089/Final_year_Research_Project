import ee
import pandas as pd

ee.Initialize(project='tree-monitor-project-494706')

roi = ee.Geometry.Point([73.8567, 18.5204]).buffer(10000)

collection = ee.ImageCollection("COPERNICUS/S2_HARMONIZED") \
    .filterBounds(roi) \
    .filterDate('2021-01-01', '2023-12-31') \
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 10))

def calculate_ndvi(image):
    ndvi = image.normalizedDifference(['B8', 'B4']).rename('NDVI')
    return image.addBands(ndvi)

ndvi_collection = collection.map(calculate_ndvi)

# Extract NDVI mean per image
def extract_data(image):
    mean = image.select('NDVI').reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=roi,
        scale=10
    )
    return ee.Feature(None, {
        'date': image.date().format(),
        'NDVI': mean.get('NDVI')
    })

features = ndvi_collection.map(extract_data).filter(ee.Filter.notNull(['NDVI']))

# Convert to pandas
data = features.getInfo()

dates = []
ndvi_values = []

for f in data['features']:
    dates.append(f['properties']['date'])
    ndvi_values.append(f['properties']['NDVI'])

df = pd.DataFrame({'date': dates, 'NDVI': ndvi_values})

df.to_csv("ndvi_data.csv", index=False)

print("CSV Saved Successfully!")