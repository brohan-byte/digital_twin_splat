import json
import numpy as np

def clean_transforms(input_path, output_path, max_distance_threshold=1.5):
    # 1. Load your transforms file
    with open(input_path, 'r') as f:
        data = json.load(f)
    
    original_frames = data['frames']
    cleaned_frames = []
    
    if not original_frames:
        print("No frames found inside the JSON file.")
        return

    # Always keep the first frame as our reference anchor
    cleaned_frames.append(original_frames[0])
    
    dropped_count = 0
    
    # 2. Filter frames based on position jumping
    for i in range(1, len(original_frames)):
        current_frame = original_frames[i]
        
        # Get the previous valid frame's position vector
        prev_matrix = np.array(cleaned_frames[-1]['transform_matrix'])
        prev_pos = prev_matrix[:3, 3] 
        
        # Get the current frame's position vector
        curr_matrix = np.array(current_frame['transform_matrix'])
        curr_pos = curr_matrix[:3, 3]
        
        # Calculate the physical distance the camera supposedly moved
        distance = np.linalg.norm(curr_pos - prev_pos)
        
        # If the camera jumped past our threshold, drop it!
        if distance > max_distance_threshold:
            print(f"Dropping {current_frame['file_path']} - Jumped by {distance:.2f} units.")
            dropped_count += 1
            continue
            
        cleaned_frames.append(current_frame)
        
    # 3. Save the repaired dictionary
    data['frames'] = cleaned_frames
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
        
    print(f"\n====== Filtering Complete ======")
    print(f"Original frames: {len(original_frames)}")
    print(f"Dropped frames:  {dropped_count}")
    print(f"Cleaned file successfully saved to: {output_path}")

# Run the cleaner
clean_transforms("transforms.json", "transforms_cleaned.json", max_distance_threshold=2.0)