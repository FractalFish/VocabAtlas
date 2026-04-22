import requests
import json
import time
import random

try:
    import nltk
    from nltk.corpus import wordnet as wn
except ImportError as exc:
    raise SystemExit(
        "Missing dependency 'nltk'. Install it with: pip install nltk"
    ) from exc

API_URL = "http://localhost:8000/api"

def get_wordnet_dataset(samples_per_category=40):
    """
    Downloads wordnet if necessary and extracts words from 3 distinct categories.
    """
    print("📚 Downloading/Verifying NLTK WordNet data...")
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)

    # Deeper WordNet synsets for distinct categories
    categories = {
        0: wn.synset('animal.n.01'),
        1: wn.synset('vehicle.n.01'),
        2: wn.synset('food.n.01')
    }

    dataset = []
    
    for label, root_synset in categories.items():
        category_words = set()
        # Traverse the hierarchy to get all sub-categories (hyponyms)
        for synset in root_synset.closure(lambda s: s.hyponyms()):
            for lemma in synset.lemmas():
                name = lemma.name()
                # Keep it simple: only single words, no underscores or numbers
                if "_" not in name and name.isalpha():
                    category_words.add(name.lower())
        
        # Take a random sample from the category
        selected_words = random.sample(list(category_words), min(samples_per_category, len(category_words)))
        for word in selected_words:
            dataset.append({"word": word, "truth": label})
            
    return dataset

def main():
    print("🚀 Starting Large-Scale GPT-2 Clustering Evaluation...")

    dataset = get_wordnet_dataset(samples_per_category=40)
    words = [item["word"] for item in dataset]
    ground_truth_labels = [item["truth"] for item in dataset]

    print(f"\n📊 Created dataset with {len(words)} total words across 3 categories (Animals, Vehicles, Food)")

    # 1. Load the model
    print("\n1️⃣ Loading GPT-2 model (this might take a few seconds)...")
    load_res = requests.post(f"{API_URL}/load-model?provider_name=huggingface&model_path=gpt2")
    if load_res.status_code != 200:
        print("Failed to load model:", load_res.text)
        return
    print("✅ Model loaded!")

    # 2. Get embeddings in batch
    print(f"\n2️⃣ Generating {len(words)} embeddings using GPT-2 (this may take 10-20 seconds)...")
    embed_payload = [{"text": word, "model_provider": "huggingface"} for word in words]
    
    start_time = time.time()
    embed_res = requests.post(f"{API_URL}/embed/batch", json=embed_payload)
    
    if embed_res.status_code != 200:
        print("Failed to get embeddings:", embed_res.text)
        return
        
    embeddings = [item["embedding"] for item in embed_res.json()]
    print(f"✅ Extracted {len(embeddings)} embeddings in {time.time() - start_time:.1f} seconds!")

    # 3. Reduce dimensionality with UMAP
    print("\n3️⃣ Reducing dimensions to 3D using UMAP...")
    reduce_res = requests.post(f"{API_URL}/reduce", json={
        "embeddings": embeddings,
        "n_components": 3,
        "n_neighbors": 15,
        "min_dist": 0.1
    })

    if reduce_res.status_code != 200:
        print("Failed to reduce dimensions:", reduce_res.text)
        return
        
    reduced_embeddings = reduce_res.json()["coordinates"]
    print(f"✅ Squeezed {len(reduced_embeddings)} embeddings down to 3D!")

    # 4. Cluster the embeddings
    print("\n4️⃣ Running HDBSCAN clustering on the 3D coordinates...")
    # Using smaller min_cluster_size since the data is dense in 3D
    cluster_res = requests.post(f"{API_URL}/cluster", json={
        "embeddings": reduced_embeddings,
        "min_cluster_size": 5,
        "min_samples": 3
    })
    
    if cluster_res.status_code != 200:
        print("Failed to cluster:", cluster_res.text)
        return
        
    predicted_labels = cluster_res.json()["labels"]
    num_clusters = cluster_res.json()["num_clusters"]
    num_noise = cluster_res.json()["num_noise"]
    print(f"✅ HDBSCAN found {num_clusters} distinct clusters, with {num_noise} words marked as noise/outliers.")

    # 5. Evaluate against ground truth
    print("\n5️⃣ Scoring the clustering structure against WordNet Ground Truth...")
    
    eval_res = requests.post(f"{API_URL}/evaluate", json={
        "predicted_labels": predicted_labels,
        "ground_truth_labels": ground_truth_labels
    })

    if eval_res.status_code != 200:
        print("Failed to evaluate:", eval_res.text)
        return

    scores = eval_res.json()
    print("\n🏆 Final Evaluation Scores:")
    print(f"NMI (Normalized Mutual Info): {scores['nmi']:.4f}")
    print(f"ARI (Adjusted Rand Index):    {scores['ari']:.4f}")
    
    if scores['nmi'] > 0.6:
        print("\n🌟 Excellent! GPT-2's geometry successfully separates these distinct semantic concepts!")
    else:
        print("\n📈 Moderate/Low score. The latent space overlaps heavily, or UMAP/HDBSCAN parameters need tuning.")

if __name__ == "__main__":
    main()
