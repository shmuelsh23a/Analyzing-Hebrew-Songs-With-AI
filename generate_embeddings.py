import pandas as pd
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
import os
import glob
from tqdm import tqdm

INPUT_CSV = os.path.join(os.path.expanduser('~'), 'Downloads', 'lyrics_for_embedding.csv')
OUTPUT_NPY = os.path.join(os.path.expanduser('~'), 'Downloads', 'embeddings.npy')
OUTPUT_IDS_CSV = os.path.join(os.path.expanduser('~'), 'Downloads', 'embedding_ids.csv')
PARTS_DIR = os.path.join(os.path.expanduser('~'), 'Downloads', 'embedding_parts')

# GTX 1650 has 4GB VRAM. We use a small batch size to prevent OOM errors.
BATCH_SIZE = 4 
SAVE_EVERY_N_SONGS = 1000  # Checkpoint interval

def generate_embeddings():
    os.makedirs(PARTS_DIR, exist_ok=True)
    
    # Check existing parts to resume
    existing_parts = sorted(glob.glob(os.path.join(PARTS_DIR, "part_*.npy")))
    start_idx = 0
    if existing_parts:
        last_part = existing_parts[-1]
        part_idx_str = os.path.basename(last_part).split('_')[1].split('.')[0]
        start_idx = int(part_idx_str)
        last_part_data = np.load(last_part)
        start_idx += len(last_part_data)
        print(f"Found {len(existing_parts)} existing parts. Resuming from song index {start_idx}...")

    print(f"Loading data from {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(df)} songs.")

    if start_idx >= len(df):
        print("All parts already generated! Proceeding to concatenate...")
    else:
        print("Checking for GPU...")
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"GPU detected: {torch.cuda.get_device_name(0)}")
            print("Using CUDA for massive speedup!")
        else:
            device = torch.device('cpu')
            print("WARNING: No GPU detected. Falling back to CPU. This will be very slow.")

        print("Loading dicta-il/neodictabert-bilingual-embed model...")
        tokenizer = AutoTokenizer.from_pretrained('dicta-il/neodictabert-bilingual-embed', trust_remote_code=True)
        model = AutoModel.from_pretrained('dicta-il/neodictabert-bilingual-embed', trust_remote_code=True)
        
        model.to(device)
        model.eval() # Set to evaluation mode

        # Extract lyrics into a list
        texts = df['lyrics'].astype(str).tolist()
        
        print(f"Generating embeddings in batches of {BATCH_SIZE}...")
        
        current_embeddings = []
        current_start_idx = start_idx
        
        # Progress bar
        with torch.no_grad(): # Disable gradient calculation for faster inference
            for i in tqdm(range(start_idx, len(texts), BATCH_SIZE), desc="Processing Batches"):
                batch_texts = texts[i:i + BATCH_SIZE]
                
                inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=4096, return_tensors="pt")
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                outputs = model(**inputs)
                embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                
                current_embeddings.append(embeddings)
                
                total_processed = i + len(batch_texts)
                if (total_processed - current_start_idx) >= SAVE_EVERY_N_SONGS or total_processed == len(texts):
                    part_arr = np.vstack(current_embeddings)
                    part_file = os.path.join(PARTS_DIR, f"part_{current_start_idx:07d}.npy")
                    np.save(part_file, part_arr)
                    print(f"\nSaved checkpoint: {part_file} (shape {part_arr.shape})")
                    current_embeddings = []
                    current_start_idx = total_processed
                
                # Clear CUDA cache periodically to be super safe with 4GB VRAM
                if torch.cuda.is_available() and i % 100 == 0:
                     torch.cuda.empty_cache()

    print("Concatenating all results...")
    existing_parts = sorted(glob.glob(os.path.join(PARTS_DIR, "part_*.npy")))
    all_embeddings_list = []
    
    print("Loading parts to memory...")
    for part in tqdm(existing_parts, desc="Loading Checkpoint Parts"):
        all_embeddings_list.append(np.load(part))
    
    if all_embeddings_list:
        final_embeddings = np.vstack(all_embeddings_list)
        print(f"Saving final embeddings array of shape {final_embeddings.shape} to {OUTPUT_NPY}...")
        np.save(OUTPUT_NPY, final_embeddings)

        print(f"Saving IDs matching the array to {OUTPUT_IDS_CSV}...")
        df[['song_id']].to_csv(OUTPUT_IDS_CSV, index=False)
        print("Finished successfully! All embeddings generated securely.")
    else:
        print("No embeddings found to concatenate.")

if __name__ == "__main__":
    generate_embeddings()
