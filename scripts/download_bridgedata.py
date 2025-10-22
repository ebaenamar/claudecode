#!/usr/bin/env python3
"""
Download BridgeData V2 Subset for Chita-32-VLA Training
========================================================

Downloads a curated subset of BridgeData V2 demonstrations
optimized for training ultra-compact VLA models.

Dataset source: https://rail.eecs.berkeley.edu/datasets/bridge_release/
HuggingFace mirror: https://huggingface.co/datasets/rail-berkeley/bridge_dataset

Subset specification:
- 1,000 demonstrations (from 60K total)
- WidowX 250 robot only
- 4 tasks: pick-place, open-drawer, close-drawer, push
- ~2 GB total size
"""

import os
import argparse
from datasets import load_dataset
from PIL import Image
import numpy as np
import json
from tqdm import tqdm

# Target tasks for Chita-32-VLA
TASK_KEYWORDS = {
    'pick_place': ['pick', 'place', 'put', 'move'],
    'open_drawer': ['open', 'drawer', 'pull'],
    'close_drawer': ['close', 'drawer', 'push drawer'],
    'push_object': ['push', 'slide']
}

TARGET_DEMOS_PER_TASK = {
    'pick_place': 400,
    'open_drawer': 200,
    'close_drawer': 200,
    'push_object': 200
}

def match_task(language_instruction):
    """Classify demonstration by language instruction."""
    lang_lower = language_instruction.lower()

    for task_name, keywords in TASK_KEYWORDS.items():
        if any(kw in lang_lower for kw in keywords):
            return task_name

    return 'other'

def resize_image(image_array, target_size=(64, 64)):
    """Resize image to 64x64 for Chita-32-VLA."""
    if isinstance(image_array, np.ndarray):
        image = Image.fromarray(image_array)
    else:
        image = image_array

    return np.array(image.resize(target_size, Image.BILINEAR))

def download_subset(output_dir, max_demos=1000, dry_run=False):
    """
    Download BridgeData V2 subset from HuggingFace.

    Args:
        output_dir: Directory to save downloaded data
        max_demos: Maximum number of demonstrations to download
        dry_run: If True, only print what would be downloaded
    """

    print("=" * 70)
    print("Chita-32-VLA BridgeData V2 Subset Downloader")
    print("=" * 70)
    print()

    # Create output directory
    if not dry_run:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'metadata'), exist_ok=True)

    print(f"Output directory: {output_dir}")
    print(f"Target demonstrations: {max_demos}")
    print(f"Image resolution: 64x64 RGB")
    print()

    # Load BridgeData V2 from HuggingFace
    print("Loading BridgeData V2 from HuggingFace...")
    print("(This may take a few minutes on first run)")
    print()

    try:
        # Load dataset in streaming mode to avoid downloading everything
        dataset = load_dataset(
            "rail-berkeley/bridge_dataset",
            split="train",
            streaming=True
        )
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print()
        print("Alternative: Manual download")
        print("1. Visit: https://rail.eecs.berkeley.edu/datasets/bridge_release/")
        print("2. Download subset for WidowX 250 robot")
        print("3. Extract to:", output_dir)
        return

    # Collect demonstrations by task
    collected = {task: [] for task in TASK_KEYWORDS.keys()}
    collected['other'] = []

    print("Filtering demonstrations by task...")
    print()

    total_processed = 0
    total_collected = 0

    for demo in tqdm(dataset, desc="Processing"):
        # Check if we have enough demos
        if total_collected >= max_demos:
            break

        total_processed += 1

        # Extract metadata
        try:
            language = demo.get('language_instruction', '')
            robot = demo.get('robot', 'unknown')

            # Filter: WidowX 250 only
            if 'widowx' not in robot.lower():
                continue

            # Classify task
            task = match_task(language)

            # Check if we need more of this task
            if task in collected and len(collected[task]) < TARGET_DEMOS_PER_TASK.get(task, 0):
                collected[task].append(demo)
                total_collected += 1

        except Exception as e:
            print(f"Warning: Failed to process demo: {e}")
            continue

        # Stop early if all tasks filled
        if all(len(collected[t]) >= TARGET_DEMOS_PER_TASK[t] for t in TASK_KEYWORDS.keys()):
            break

    print()
    print("Collection summary:")
    print("-" * 50)
    for task, demos in collected.items():
        if task != 'other':
            target = TARGET_DEMOS_PER_TASK.get(task, 0)
            print(f"  {task:15s}: {len(demos):4d} / {target:4d} demos")
    print("-" * 50)
    print(f"  Total collected: {total_collected} / {max_demos}")
    print(f"  Total processed: {total_processed}")
    print()

    if dry_run:
        print("Dry run complete. No files written.")
        return

    # Save demonstrations
    print("Saving demonstrations...")
    print()

    manifest = []
    demo_idx = 0

    for task, demos in collected.items():
        if task == 'other':
            continue

        for demo in tqdm(demos, desc=f"Saving {task}"):
            try:
                # Extract image and action
                image = demo.get('image', None)
                action = demo.get('action', None)
                language = demo.get('language_instruction', '')

                if image is None or action is None:
                    continue

                # Resize image to 64x64
                image_resized = resize_image(image, (64, 64))

                # Save image
                image_filename = f"{demo_idx:06d}.png"
                image_path = os.path.join(output_dir, 'images', image_filename)
                Image.fromarray(image_resized).save(image_path)

                # Save metadata
                metadata = {
                    'demo_id': demo_idx,
                    'task': task,
                    'language': language,
                    'action': action.tolist() if isinstance(action, np.ndarray) else action,
                    'image_file': image_filename
                }

                metadata_filename = f"{demo_idx:06d}.json"
                metadata_path = os.path.join(output_dir, 'metadata', metadata_filename)
                with open(metadata_path, 'w') as f:
                    json.dump(metadata, f, indent=2)

                manifest.append(metadata)
                demo_idx += 1

            except Exception as e:
                print(f"Warning: Failed to save demo: {e}")
                continue

    # Save manifest
    manifest_path = os.path.join(output_dir, 'manifest.json')
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    print()
    print("=" * 70)
    print("Download complete!")
    print("=" * 70)
    print(f"Saved {len(manifest)} demonstrations to: {output_dir}")
    print()
    print("Dataset structure:")
    print(f"  {output_dir}/")
    print(f"    images/       - 64x64 RGB images ({len(manifest)} files)")
    print(f"    metadata/     - Action and language annotations ({len(manifest)} files)")
    print(f"    manifest.json - Complete dataset manifest")
    print()
    print("Next steps:")
    print("1. Train Chita-32-VLA: python scripts/train_vla.py")
    print("2. Evaluate: python scripts/evaluate_vla.py")
    print("3. Deploy to ESP32: scripts/deploy_vla.sh")
    print()

def create_synthetic_dataset(output_dir, num_demos=100):
    """
    Create synthetic dataset for testing (without downloading real data).

    Useful for development and CI/CD.
    """
    print("Creating synthetic dataset for testing...")
    print()

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'metadata'), exist_ok=True)

    manifest = []

    tasks = list(TASK_KEYWORDS.keys())

    for i in tqdm(range(num_demos), desc="Generating"):
        # Random task
        task = tasks[i % len(tasks)]

        # Synthetic image (random noise)
        image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        image_filename = f"{i:06d}.png"
        image_path = os.path.join(output_dir, 'images', image_filename)
        Image.fromarray(image).save(image_path)

        # Synthetic action (7-DOF)
        action = np.random.randn(7).tolist()

        # Synthetic language
        language_templates = {
            'pick_place': "pick up object and place it",
            'open_drawer': "open the drawer",
            'close_drawer': "close the drawer",
            'push_object': "push the object forward"
        }
        language = language_templates[task]

        # Metadata
        metadata = {
            'demo_id': i,
            'task': task,
            'language': language,
            'action': action,
            'image_file': image_filename,
            'synthetic': True
        }

        metadata_filename = f"{i:06d}.json"
        metadata_path = os.path.join(output_dir, 'metadata', metadata_filename)
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        manifest.append(metadata)

    # Save manifest
    manifest_path = os.path.join(output_dir, 'manifest.json')
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    print()
    print(f"Created {num_demos} synthetic demonstrations in: {output_dir}")
    print()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Download BridgeData V2 subset for Chita-32-VLA'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default='data/bridgedata_subset',
        help='Output directory for downloaded data'
    )

    parser.add_argument(
        '--max-demos',
        type=int,
        default=1000,
        help='Maximum number of demonstrations to download'
    )

    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Print what would be downloaded without actually downloading'
    )

    parser.add_argument(
        '--synthetic',
        action='store_true',
        help='Create synthetic dataset for testing (no real download)'
    )

    parser.add_argument(
        '--synthetic-size',
        type=int,
        default=100,
        help='Number of synthetic demonstrations to generate'
    )

    args = parser.parse_args()

    if args.synthetic:
        create_synthetic_dataset(args.output_dir, args.synthetic_size)
    else:
        download_subset(args.output_dir, args.max_demos, args.dry_run)
