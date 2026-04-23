import random
import time

import requests

try:
    import nltk
    from nltk.corpus import wordnet as wn
except ImportError as exc:
    raise SystemExit(
        "Missing dependency 'nltk'. Install it with: pip install nltk"
    ) from exc

API_URL = "http://localhost:8000/api"


def get_wordnet_dataset(samples_per_category: int = 40, seed: int = 42):
    """Download WordNet if needed and extract words from 3 distinct categories."""
    print("Downloading/verifying NLTK WordNet data...")
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)

    categories = {
        0: wn.synset("animal.n.01"),
        1: wn.synset("vehicle.n.01"),
        2: wn.synset("food.n.01"),
    }

    dataset = []
    rng = random.Random(seed)

    for label, root_synset in categories.items():
        category_words = set()

        for synset in root_synset.closure(lambda s: s.hyponyms()):
            for lemma in synset.lemmas():
                name = lemma.name()
                if "_" not in name and name.isalpha():
                    category_words.add(name.lower())

        selected_words = rng.sample(list(category_words), min(samples_per_category, len(category_words)))
        for word in selected_words:
            dataset.append({"word": word, "truth": label})

    return dataset


def main():
    print("Starting large-scale GPT-2 clustering evaluation...")

    dataset = get_wordnet_dataset(samples_per_category=40, seed=42)
    words = [item["word"] for item in dataset]
    ground_truth_labels = [item["truth"] for item in dataset]

    print(f"Created dataset with {len(words)} words across 3 categories (animals, vehicles, food)")

    print("1) Loading GPT-2 model...")
    load_res = requests.post(f"{API_URL}/load-model?provider_name=huggingface&model_path=gpt2")
    if load_res.status_code != 200:
        print("Failed to load model:", load_res.text)
        return
    print("Model loaded.")

    print(f"2) Generating {len(words)} embeddings using GPT-2...")
    embed_payload = [{"text": word, "model_provider": "huggingface"} for word in words]

    start_time = time.time()
    embed_res = requests.post(f"{API_URL}/embed/batch", json=embed_payload)

    if embed_res.status_code != 200:
        print("Failed to get embeddings:", embed_res.text)
        return

    embeddings = [item["embedding"] for item in embed_res.json()]
    print(f"Extracted {len(embeddings)} embeddings in {time.time() - start_time:.1f}s.")

    print("3) Reducing dimensions to 3D using UMAP...")
    reduce_res = requests.post(
        f"{API_URL}/reduce",
        json={
            "embeddings": embeddings,
            "n_components": 3,
            "n_neighbors": 15,
            "min_dist": 0.1,
        },
    )

    if reduce_res.status_code != 200:
        print("Failed to reduce dimensions:", reduce_res.text)
        return

    reduced_embeddings = reduce_res.json()["coordinates"]
    print(f"Reduced {len(reduced_embeddings)} embeddings to 3D.")

    print("4) Running HDBSCAN clustering on the 3D coordinates...")
    cluster_res = requests.post(
        f"{API_URL}/cluster",
        json={
            "embeddings": reduced_embeddings,
            "min_cluster_size": 5,
            "min_samples": 3,
        },
    )

    if cluster_res.status_code != 200:
        print("Failed to cluster:", cluster_res.text)
        return

    predicted_labels = cluster_res.json()["labels"]
    num_clusters = cluster_res.json()["num_clusters"]
    num_noise = cluster_res.json()["num_noise"]
    print(f"HDBSCAN found {num_clusters} clusters with {num_noise} noise points.")

    print("5) Scoring clustering against WordNet ground truth...")
    eval_res = requests.post(
        f"{API_URL}/evaluate",
        json={
            "predicted_labels": predicted_labels,
            "ground_truth_labels": ground_truth_labels,
        },
    )

    if eval_res.status_code != 200:
        print("Failed to evaluate:", eval_res.text)
        return

    scores = eval_res.json()
    print("Final evaluation scores:")
    print(f"NMI: {scores['nmi']:.4f}")
    print(f"ARI: {scores['ari']:.4f}")

    if scores["nmi"] > 0.6:
        print("Result: strong semantic separation.")
    else:
        print("Result: moderate/low separation; tune UMAP/HDBSCAN parameters.")


if __name__ == "__main__":
    main()
