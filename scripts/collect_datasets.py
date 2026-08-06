import os
import openml
import pandas as pd
import logging
from typing import List

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

def collect_openml_datasets(min_instances=100, max_instances=10000, 
                            max_features=500, max_classes=20, 
                            target_count=150) -> List[int]:
    """
    Collects high-quality tabular classification datasets from OpenML.
    """
    logging.info("Querying OpenML for classification datasets...")
    
    # We filter datasets based on metadata
    datalist = openml.datasets.list_datasets(output_format="dataframe")
    
    # Filter for classification (typically indicated by Target Feature or Number of Classes)
    # Filter constraints
    mask = (
        (datalist["NumberOfInstances"] >= min_instances) &
        (datalist["NumberOfInstances"] <= max_instances) &
        (datalist["NumberOfFeatures"] <= max_features) &
        (datalist["NumberOfClasses"] >= 2) &
        (datalist["NumberOfClasses"] <= max_classes) &
        (datalist["NumberOfInstancesWithMissingValues"] < (0.5 * datalist["NumberOfInstances"]))
    )
    
    filtered = datalist[mask].copy()
    
    # Sort by number of instances (prefer smaller for fast benchmarking, but well distributed)
    filtered = filtered.sort_values("NumberOfInstances", ascending=True)
    
    # Remove obvious duplicates by name
    filtered = filtered.drop_duplicates(subset=["name"])
    
    # Select target count
    selected_datasets = filtered.head(target_count)
    
    dataset_ids = selected_datasets["did"].tolist()
    
    logging.info(f"Successfully discovered {len(dataset_ids)} highly qualified datasets.")
    logging.info(f"Dataset IDs: {dataset_ids[:10]} ...")
    
    return dataset_ids

if __name__ == "__main__":
    collect_openml_datasets()
