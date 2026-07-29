import numpy as np
import torch
from PIL import ImageFilter, Image, ImageDraw
from crp.image import get_crop_range, imgify
from torchvision.transforms.functional import gaussian_blur
from zennit.core import stabilize
import os
from argparse import ArgumentParser
from typing import List
from functools import partial
import torchvision
import umap
import yaml
from sklearn.cluster import KMeans

from shortcut_mitigation.render import mystroke

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import zennit.image as zimage
from sklearn.svm import LinearSVC



@torch.no_grad()
def vis_opaque_img_border(data_batch, heatmaps, rf=False, alpha=0.3, vis_th=0.1, crop_th=0.01,
                          kernel_size=51, save_dir='positive_samples/isic_masks', filename=None) -> Image.Image:
    """
    Draws reference images. The function lowers the opacity in regions with relevance lower than max(relevance)*vis_th.
    In addition, the reference image can be cropped where relevance is less than max(relevance)*crop_th by setting 'rf' to True.

    Parameters:
    ----------
    data_batch: torch.Tensor
        original images from dataset without FeatureVisualization.preprocess() applied to it
    heatmaps: torch.Tensor
        ouput heatmap tensor of the CondAttribution call
    rf: boolean
        Computes the CRP heatmap for a single neuron and hence restricts the heatmap to the receptive field.
        The amount of cropping is further specified by the 'crop_th' argument.
    alpha: between [0 and 1]
        Regulates the transparency in low relevance regions.
    vis_th: between [0 and 1)
        Visualization Threshold: Increases transparency in regions where relevance is smaller than max(relevance)*vis_th.
    crop_th: between [0 and 1)
        Cropping Threshold: Crops the image in regions where relevance is smaller than max(relevance)*crop_th.
        Cropping is only applied, if receptive field 'rf' is set to True.
    kernel_size: scalar
        Parameter of the torchvision.transforms.functional.gaussian_blur function used to smooth the CRP heatmap.
    save_dir: str, optional
        Directory path to save vis_mask for each sample. If None, masks are not saved.

    Returns:
    --------
    image: list of PIL.Image objects
        If 'rf' is True, reference images have different shapes.

    """

    if alpha > 1 or alpha < 0:
        raise ValueError("'alpha' must be between [0, 1]")
    if vis_th >= 1 or vis_th < 0:
        raise ValueError("'vis_th' must be between [0, 1)")
    if crop_th >= 1 or crop_th < 0:
        raise ValueError("'crop_th' must be between [0, 1)")

    imgs = []
    for i in range(len(data_batch)):

        img = data_batch[i]

        filtered_heat = gaussian_blur(heatmaps[i].unsqueeze(0), kernel_size=kernel_size)[0]
        filtered_heat = filtered_heat.abs() / (filtered_heat.abs().max() + 1e-8)
        vis_mask = filtered_heat > vis_th
        

        inv_mask = ~vis_mask
        outside = (img * vis_mask).sum((1, 2)).mean(0) / stabilize(vis_mask.sum()) > 0.5

        img = img * vis_mask + img * inv_mask * 0 + outside * 0 * inv_mask * (1 - alpha)

        img = imgify(img.detach().cpu()).convert('RGBA')

        img_ = np.array(img).copy()
        img_[..., 3] = (vis_mask * 255).detach().cpu().numpy().astype(np.uint8)
        img_ = mystroke(Image.fromarray(img_), 1, color='black' if outside else 'black')
        #print(img, img_)

        img.paste(img_, (0, 0), img_)

        img_rgb = img.convert('RGB')
        imgs.append(img_rgb)
        
        # Save image with corresponding filename as mask
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            neuron_save_dir = os.path.join(save_dir, f'spu_masks')
            org_save_dir = os.path.join(save_dir, f'org')
            os.makedirs(neuron_save_dir, exist_ok=True)
            os.makedirs(org_save_dir, exist_ok=True)
            if filename is not None:
                img_save_path = os.path.join(neuron_save_dir, f"{filename[i][-12:-4]}.png") #-12:-4
                org_img_save_path = os.path.join(org_save_dir, f"{filename[i][-12:-4]}.png")
            else:
                img_save_path = os.path.join(neuron_save_dir, f"vis_img_sample_{i}.png")
            img_rgb.save(img_save_path)
            org_img = imgify(data_batch[i].detach().cpu()).convert('RGB')
            org_img.save(org_img_save_path)
            #print(img_rgb, org_img)

    return imgs

def get_cluster_filenames(save_dir, neuron_idx, cluster_label=0):
    """
    Return all filenames from the CSV file where cluster_label matches the
    specified value. If cluster_label is None, returns all filenames.

    Parameters:
    ----------
    save_dir: str
        Directory where cluster CSV files are saved
    neuron_idx: int
        Neuron index to construct the CSV file path
    cluster_label: int or None, default=0
        Cluster label to filter by. If None, returns all filenames.

    Returns:
    --------
    filenames: list
        List of filenames (strings) where cluster_label matches the specified
        value, or all filenames if cluster_label is None. Returns empty list if
        file doesn't exist or no matches found.
    """
    #cluster_file = os.path.join(save_dir, 'clusters', f'clusters_neuron_{neuron_idx}.csv')
    
    #if not os.path.exists(cluster_file):
    #    print(f"Warning: Cluster file not found: {cluster_file}")
    #    return []
    
    try:
        # Load CSV file
        cluster_df = pd.read_csv('positive_samples/isic_00/clusters/clusters_rel_b2_ep0.csv')
        cluster_df = cluster_df[cluster_df.patches == 1]
        # Get the minimum count between the two classes
        min_count = cluster_df['patches'].value_counts().min()

        # Sample equal number of rows from each class
        balanced_df = (
            cluster_df.groupby('patches', group_keys=False)
            .apply(lambda x: x.sample(min_count, random_state=42))
        )

        # Shuffle the final dataset (optional)
        balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

        # Filter for specified cluster label, or return all if cluster_label is None
        if cluster_label is None:
            filtered_df = balanced_df
            print(f"Found {len(filtered_df)} filenames (all clusters)")
        else:
            filtered_df = cluster_df[cluster_df['cluster_label'] == cluster_label]
            print(f"Found {len(filtered_df)} filenames with cluster_label={cluster_label}")
        
        # Get filenames
        filenames = filtered_df['filename'].tolist()
        
        return filenames
    
    except Exception as e:
        print(f"Error reading cluster file {cluster_file}: {e}")
        return []
    
def save_img_and_mask(img, heatmaps, rf=False, alpha=0.4, vis_th=0.2, crop_th=0.01, 
                      kernel_size=51, save_dir='positive_samples/isic_masks', filename=None, save_mask=False, save_img=True):
    save_dir_lrp = os.path.join(save_dir, 'lrp')
    os.makedirs(save_dir_lrp, exist_ok=True)


    filtered_heat = gaussian_blur(heatmaps.unsqueeze(0), kernel_size=kernel_size)[0]
    filtered_heat = filtered_heat.abs() / (filtered_heat.abs().max() + 1e-8)
    vis_mask = filtered_heat > vis_th

    if save_mask:
        vis_mask_np = vis_mask.detach().cpu().numpy()
        mask_save_dir = os.path.join(save_dir_lrp, f'lrp_mask')
        os.makedirs(mask_save_dir, exist_ok=True)
        save_path = os.path.join(mask_save_dir, f"{filename}.npy")
        np.save(save_path, vis_mask_np)

    inv_mask = ~vis_mask
    outside = (img * vis_mask).sum((1, 2)).mean(0) / stabilize(vis_mask.sum()) > 0.5
    img = img * vis_mask + img * inv_mask * 0.4 + outside * 0 * inv_mask * (1 - 0.4)

    img = imgify(img.detach().cpu()).convert('RGBA')
    img_ = np.array(img).copy()
    img_[..., 3] = (vis_mask * 255).detach().cpu().numpy().astype(np.uint8)
    img_ = mystroke(Image.fromarray(img_), 1, color='black' if outside else 'black')
    img.paste(img_, (0, 0), img_)
    img_rgb = img.convert('RGB')
    neuron_save_dir = os.path.join(save_dir_lrp, f'lrp_vis')
    if save_img:
        os.makedirs(neuron_save_dir, exist_ok=True)
        img_save_path = os.path.join(neuron_save_dir, f"lrp_{filename}.png")
        img_rgb.save(img_save_path)


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def train_cav_for_cluster(embeddings, cluster_labels, cluster_id, random_state=42):
    """
    Train a LinearSVC classifier for a specific cluster and return the concept
    activation vector (CAV).

    Parameters:
    ----------
    embeddings: np.ndarray
        Embeddings array of shape (n_samples, n_features)
    cluster_labels: np.ndarray
        Cluster labels array of shape (n_samples,)
    cluster_id: int
        The cluster ID to train the CAV for
    random_state: int, default=42
        Random state for LinearSVC

    Returns:
    --------
    cav: np.ndarray
        Concept activation vector (coefficient vector) of shape (n_features,)
    clf: LinearSVC
        Trained LinearSVC classifier
    """
    # Create binary labels: 1 for samples in cluster, 0 for samples not in cluster
    embeddings = _to_numpy(embeddings)
    binary_labels = (_to_numpy(cluster_labels) == cluster_id).astype(int)

    # Check if we have both positive and negative samples
    n_positive = binary_labels.sum()
    n_negative = len(binary_labels) - n_positive

    if n_positive == 0:
        raise ValueError(f"No samples found in cluster {cluster_id}")
    if n_negative == 0:
        raise ValueError(f"All samples are in cluster {cluster_id}, cannot train classifier")

    # Train LinearSVC
    clf = LinearSVC(random_state=random_state, max_iter=10000)
    clf.fit(embeddings, binary_labels)

    # Extract concept activation vector (coefficient vector)
    cav = clf.coef_[0]

    print(f"Trained CAV for cluster {cluster_id}: "
          f"{n_positive} positive samples, {n_negative} negative samples, "
          f"CAV shape: {cav.shape}")

    return cav, clf


def train_cavs_for_all_clusters(embeddings, cluster_labels, random_state=42):
    """
    Train CAVs for all clusters and return a dictionary mapping cluster_id to CAV.

    Parameters:
    ----------
    embeddings: np.ndarray
        Embeddings array of shape (n_samples, n_features)
    cluster_labels: np.ndarray
        Cluster labels array of shape (n_samples,)
    random_state: int, default=42
        Random state for LinearSVC

    Returns:
    --------
    cavs: dict
        Dictionary mapping cluster_id to (cav, clf) tuple
    """
    unique_clusters = np.unique(cluster_labels)
    cavs = {}

    for cluster_id in unique_clusters:
        try:
            cav, clf = train_cav_for_cluster(
                embeddings, cluster_labels, cluster_id, random_state=random_state
            )
            cavs[cluster_id] = {'cav': cav, 'clf': clf}
        except ValueError as e:
            print(f"Warning: {e}, skipping cluster {cluster_id}")

    return cavs