# Get more data for the graph
wget -O data.zip https://datashare.biochem.mpg.de/s/fP6MKhLRfceWwxC/download
unzip data.zip
mv data/downloads .
mv data/imports/curated imports/
mv data/imports/databases imports/
mv data/reports .
rm -rf data

