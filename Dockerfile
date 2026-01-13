# Use Miniconda3 as the base image
FROM continuumio/miniconda3

# Set working directory
WORKDIR /app

# Install system dependencies
# libGL is often required for opencv
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    unzip \
    && rm -rf /var/lib/apt/lists/*

# Copy environment configuration
COPY environment.yml .

# Create Conda environment
RUN conda env create -f environment.yml

# Activate environment in shell
SHELL ["conda", "run", "-n", "face", "/bin/bash", "-c"]

# Copy project files
COPY . .

# Install the local deepface package
# Assuming setup.py is inside the deepface directory as observed in the file structure
RUN pip install -e ./deepface

# Setup weights
# Create the weights directory
RUN mkdir -p /root/.deepface/weights

# Move and unzip the weights file if it exists in the build context
# We use a wildcard and a conditional to handle if the file is not strictly there, 
# although based on context it is.
RUN if [ -f VGGFace2_DeepFace_weights_val-0.9034.h5.zip ]; then \
        unzip -o VGGFace2_DeepFace_weights_val-0.9034.h5.zip -d /root/.deepface/weights/; \
    fi

# Define environment variables if needed
ENV PYTHONUNBUFFERED=1

# Set the entrypoint to run the main detection script using the conda environment
ENTRYPOINT ["conda", "run", "--no-capture-output", "-n", "face", "python", "deepface_emotion_detection.py"]

# Default arguments (can be overridden)
CMD ["--help"]
