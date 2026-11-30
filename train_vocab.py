import cv2
import numpy as np
import os
import glob

def generate_and_save_vocabulary(sequence_path="00", num_clusters=1000):
    print("====== Starting Vocabulary Training ======")
    seq_path = "frames"
    left_paths = sorted(glob.glob(os.path.join(seq_path, "*.png")))
    print(left_paths)
    if not left_paths:
        print(f"Error: No images found")
        return


    orb = cv2.ORB_create(nfeatures=2000)
    

    bow_trainer = cv2.BOWKMeansTrainer(num_clusters)
    

    training_paths = left_paths[::5]
    print(f"Extracting features from {len(training_paths)} subsampled frames...")

    descriptors_added = 0
    for idx, path in enumerate(training_paths):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
            
        _, des = orb.detectAndCompute(img, None)
        
        if des is not None:
            bow_trainer.add(np.float32(des))
            descriptors_added += des.shape[0]
            
        if idx % 10 == 0:
            print(f"  Processed {idx}/{len(training_paths)} images...")

    print(f"Collected a pool of {descriptors_added} total ORB descriptors.")
    
    vocabulary = bow_trainer.cluster()
    vocab_path = "orb_vocab.npy"
    np.save(vocab_path, vocabulary)
    print(f"Success! Vocabulary matrix saved as '{vocab_path}' with shape: {vocabulary.shape}")

if __name__ == "__main__":
    generate_and_save_vocabulary(sequence_path="00", num_clusters=1000)