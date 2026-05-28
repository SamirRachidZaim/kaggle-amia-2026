import kagglehub
import os

# Download latest version
path = kagglehub.competition_download('amia-public-challenge-2026')

print("Path to competition files:", path)
