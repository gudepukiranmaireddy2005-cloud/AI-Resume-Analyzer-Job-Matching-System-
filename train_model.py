import time
from src.model.trainer import train_scratch_matcher

def main():
    print("=" * 65)
    print("  SkillGraph-XAI: Training Custom Siamese Neural Matcher")
    print("  (Note: No pre-trained weights used. Training 100% from scratch)")
    print("=" * 65)
    
    start_time = time.time()
    def log_progress(epoch, total_epochs, loss):
        print(f"[*] Epoch [{epoch:02d}/{total_epochs:02d}] - Loss: {loss:.6f}")

    res = train_scratch_matcher(epochs=15, batch_size=8, lr=0.002, progress_callback=log_progress)
    elapsed = time.time() - start_time
    
    print("-" * 65)
    print(f"[SUCCESS] Training Completed Successfully in {elapsed:.2f} seconds!")
    print(f"[*] Total Vocabulary Size : {res['vocab_size']} unique tokens")
    print(f"[*] Dataset Pairs Trained : {res['dataset_pairs']}")
    print(f"[*] Final MSE Loss        : {res['final_loss']}")
    print(f"[*] Model Checkpoint      : models/skillgraph_siamese.pt")
    print(f"[*] Vocabulary File       : models/vocab.json")
    print("=" * 65)

if __name__ == "__main__":
    main()
