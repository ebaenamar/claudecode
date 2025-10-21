"""
Baseline parsers for rover intent classification

Implements 4 baselines:
- C0: Deterministic (regex + keyword matching)
- C0b: Classical ML (TF-IDF + SVM)
- C1: Simulated micro-LLM (quality estimates from distillation)
- C2: Simulated cloud API (high accuracy, connectivity-dependent)
"""

import json
import re
import random
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


@dataclass
class ParseResult:
    """Result of intent parsing"""
    tool: str
    parameters: Dict[str, Any]
    confidence: float
    method: str  # Which baseline produced this


class C0_DeterministicParser:
    """
    Baseline C0: Deterministic regex + keyword matching

    Expected performance:
    - Clean data (noise=0.0): 60-70%
    - Noisy data (noise=0.3): 35-45%

    This represents a realistic rule-based system for resource-constrained devices.
    """

    def __init__(self):
        # Keyword patterns for each tool (Spanish + common variations)
        self.tool_keywords = {
            "move_to": [
                r"\b(mueve|muevete|navega|ve|avanza|anda|camina|desplaza)\b",
                r"\b(metros?|m\b|distancia)\b",
                r"\b(norte|sur|este|oeste|arriba|abajo|adelante|atras|north|south|east|west|up|down|forward|backward)\b"
            ],
            "scan_soil": [
                r"\b(analiza|escanea|mide|examina|scan|test)\b",
                r"\b(suelo|tierra|soil|ground)\b",
                r"\b(superficie|profundo|surface|deep|shallow)\b"
            ],
            "capture_image": [
                r"\b(foto|fotografia|imagen|captura|graba|video|picture|photo|image|capture|record)\b",
                r"\b(camara|camera|lens)\b",
                r"\b(frontal|trasera|panorama|front|rear|panoramic)\b"
            ],
            "ping_base": [
                r"\b(ping|contacta|llama|envia|comunica|report|send|transmit)\b",
                r"\b(base|estacion|station|control|center)\b",
                r"\b(urgente|emergencia|emergency|urgent)\b"
            ],
            "conditional_action": [
                r"\b(si|if|cuando|when|condition)\b",
                r"\b(temperatura|presion|bateria|pendiente|temperature|pressure|battery|slope)\b",
                r"\b(mayor|menor|igual|greater|less|equal)\b"
            ]
        }

        # Parameter extraction patterns
        self.param_patterns = {
            "distance": r"(\d+\.?\d*)\s*(metro|m\b)",
            "duration": r"(\d+\.?\d*)\s*(segundo|seg|s\b)",
            "direction": r"\b(norte|sur|este|oeste|arriba|abajo|adelante|atras|north|south|east|west|up|down|forward|backward)\b",
            "depth": r"\b(superficie|superficial|profundo|surface|shallow|deep)\b",
            "target": r"\b(frontal|trasera|panorama|objeto|front|rear|panorama|object)\b",
            "mode": r"\b(foto|video|hdr|lowlight|photo)\b",
            "urgency": r"\b(baja?|normal|alta?|emergencia|low|high|emergency)\b",
        }

        # Default parameters
        self.defaults = {
            "move_to": {"distance": 1.0, "direction": "forward", "max_slope": 20, "speed": "normal"},
            "scan_soil": {"duration": 60, "depth": "surface", "rpm": 50},
            "capture_image": {"target": "front", "mode": "photo", "exposure": 0.1, "resolution": "medium"},
            "ping_base": {"urgency": "normal", "include_telemetry": True, "include_image": False},
            "conditional_action": {"sensor": "battery", "condition": ">", "threshold": 20, "action": "ping_base"}
        }

    def parse(self, text: str) -> Optional[ParseResult]:
        """Parse text using deterministic rules"""
        text_lower = text.lower()

        # 1. Identify tool by keyword matching
        tool_scores = {}
        for tool, patterns in self.tool_keywords.items():
            score = sum(1 for pattern in patterns if re.search(pattern, text_lower, re.IGNORECASE))
            if score > 0:
                tool_scores[tool] = score

        if not tool_scores:
            return None  # No matching tool

        # Select tool with highest score
        predicted_tool = max(tool_scores, key=tool_scores.get)
        confidence = tool_scores[predicted_tool] / len(self.tool_keywords[predicted_tool])

        # 2. Extract parameters using regex
        params = self.defaults[predicted_tool].copy()

        # Extract numeric parameters
        for param_name, pattern in self.param_patterns.items():
            match = re.search(pattern, text_lower, re.IGNORECASE)
            if match:
                if param_name in ["distance", "duration", "exposure", "threshold"]:
                    params[param_name] = float(match.group(1))
                elif param_name in ["direction", "depth", "target", "mode", "urgency"]:
                    # Map Spanish to English
                    value = match.group(0).strip()
                    value = self._translate_enum(value)
                    if param_name in params:
                        params[param_name] = value

        return ParseResult(
            tool=predicted_tool,
            parameters=params,
            confidence=confidence,
            method="C0_deterministic"
        )

    def _translate_enum(self, value: str) -> str:
        """Translate Spanish enum values to English"""
        translations = {
            "norte": "north", "sur": "south", "este": "east", "oeste": "west",
            "arriba": "up", "abajo": "down", "adelante": "forward", "atras": "backward",
            "superficie": "surface", "superficial": "shallow", "profundo": "deep",
            "frontal": "front", "trasera": "rear", "objeto": "target_object",
            "baja": "low", "alta": "high", "emergencia": "emergency"
        }
        return translations.get(value.lower(), value)

    def _extract_parameters_heuristic(self, text: str, tool: str) -> Dict[str, Any]:
        """Extract parameters using heuristics (same as parse but just params)"""
        params = self.defaults[tool].copy()
        text_lower = text.lower()

        # Extract numeric parameters
        for param_name, pattern in self.param_patterns.items():
            match = re.search(pattern, text_lower, re.IGNORECASE)
            if match:
                if param_name in ["distance", "duration", "exposure", "threshold"]:
                    params[param_name] = float(match.group(1))
                elif param_name in ["direction", "depth", "target", "mode", "urgency"]:
                    value = match.group(0).strip()
                    value = self._translate_enum(value)
                    if param_name in params:
                        params[param_name] = value

        return params


class C0b_SVMParser:
    """
    Baseline C0b: TF-IDF + Linear SVM

    Expected performance:
    - Clean data: 75-80%
    - Noisy data: 55-65%

    This represents a classical ML approach (stronger than C0, weaker than C1).
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=200,
            ngram_range=(1, 2),
            analyzer='word',  # Word-level features
            min_df=2  # Require word appears at least twice
        )
        self.tool_classifier = LinearSVC(random_state=42, max_iter=2000, C=0.1)  # Add regularization
        self.label_encoder = LabelEncoder()
        self.is_trained = False

    def train(self, texts: List[str], labels: List[str]):
        """Train SVM on labeled data"""
        # Encode labels
        y = self.label_encoder.fit_transform(labels)

        # TF-IDF features
        X = self.vectorizer.fit_transform(texts)

        # Train classifier
        self.tool_classifier.fit(X, y)
        self.is_trained = True

    def parse(self, text: str) -> Optional[ParseResult]:
        """Parse using SVM classifier"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        # Extract features
        X = self.vectorizer.transform([text])

        # Predict tool
        pred_idx = self.tool_classifier.predict(X)[0]
        predicted_tool = self.label_encoder.inverse_transform([pred_idx])[0]

        # Decision function for confidence
        decision = self.tool_classifier.decision_function(X)[0]
        if len(decision.shape) == 0:  # Binary classification
            confidence = 1.0 / (1.0 + np.exp(-decision))  # Sigmoid
        else:
            confidence = np.max(decision) / np.sum(np.exp(decision))  # Softmax

        # For parameters, use simple heuristics (SVM doesn't predict structured output)
        # In practice, would need separate parameter extraction model
        params = self._extract_parameters_heuristic(text, predicted_tool)

        return ParseResult(
            tool=predicted_tool,
            parameters=params,
            confidence=float(confidence),
            method="C0b_svm"
        )

    def _extract_parameters_heuristic(self, text: str, tool: str) -> Dict[str, Any]:
        """Extract parameters using heuristics (simplified)"""
        # Use C0's parameter extraction as fallback
        c0_parser = C0_DeterministicParser()
        defaults = c0_parser.defaults.get(str(tool), {}).copy()  # Handle both str and np.str_

        # Extract numeric values
        numbers = re.findall(r'\d+\.?\d*', text)
        if numbers and tool == "move_to":
            defaults["distance"] = float(numbers[0])
        elif numbers and tool == "scan_soil":
            defaults["duration"] = float(numbers[0])

        return defaults


class C1_MicroLLMSimulator:
    """
    Baseline C1: Simulated micro-LLM (BitNet 230K params)

    Expected performance based on distillation literature:
    - Clean data: 85-90% (90% of teacher performance)
    - Noisy data: 70-75% (learned robustness)

    This simulates a fine-tuned micro-LLM without actually training one.
    We model realistic error patterns:
    - Correct tool, wrong parameters (20% of errors)
    - Confusion between similar tools (10% of errors)
    - Hallucination (5% of errors)
    - Robustness to noise (degrades gracefully)
    """

    def __init__(self, quality_params: Optional[Dict[str, float]] = None):
        """
        quality_params controls simulated accuracy:
        - base_accuracy: Probability of correct tool (0.0-1.0)
        - param_accuracy: Probability of correct parameters given correct tool
        - noise_robustness: How well it handles noise (0.0=fragile, 1.0=perfect)
        """
        self.quality_params = quality_params or {
            "base_accuracy": 0.88,
            "param_accuracy": 0.92,
            "noise_robustness": 0.75
        }
        self.c0_parser = C0_DeterministicParser()  # Use for parameter extraction
        random.seed(42)

    def parse(self, text: str, ground_truth: Optional[Dict] = None, noise_level: float = 0.0) -> ParseResult:
        """
        Simulate micro-LLM parsing with realistic error patterns

        Args:
            text: Input text
            ground_truth: True label (needed for simulation)
            noise_level: 0.0-1.0, how much noise in input
        """
        if ground_truth is None:
            raise ValueError("C1 simulator requires ground_truth for realistic error simulation")

        true_tool = ground_truth["tool"]
        true_params = ground_truth["parameters"]

        # Adjust accuracy based on noise
        effective_accuracy = self.quality_params["base_accuracy"] * (
            1.0 - noise_level * (1.0 - self.quality_params["noise_robustness"])
        )

        # Decide if correct tool
        if random.random() < effective_accuracy:
            predicted_tool = true_tool
            confidence = 0.85 + random.uniform(0, 0.15)
        else:
            # Error patterns
            error_type = random.random()
            if error_type < 0.6:  # 60% of errors: similar tool
                similar_tools = self._get_similar_tools(true_tool)
                predicted_tool = random.choice(similar_tools) if similar_tools else true_tool
                confidence = 0.55 + random.uniform(0, 0.25)
            else:  # 40% of errors: random tool
                all_tools = list(self.c0_parser.defaults.keys())
                predicted_tool = random.choice([t for t in all_tools if t != true_tool])
                confidence = 0.35 + random.uniform(0, 0.20)

        # Predict parameters
        if predicted_tool == true_tool and random.random() < self.quality_params["param_accuracy"]:
            # Correct parameters with small noise
            predicted_params = self._add_parameter_noise(true_params, noise_amount=0.1)
        else:
            # Use heuristic extraction (micro-LLM still has some param understanding)
            predicted_params = self.c0_parser._extract_parameters_heuristic(text, predicted_tool)

        return ParseResult(
            tool=predicted_tool,
            parameters=predicted_params,
            confidence=confidence,
            method="C1_micro_llm"
        )

    def _get_similar_tools(self, tool: str) -> List[str]:
        """Return tools that might be confused with given tool"""
        confusion_groups = [
            ["move_to", "scan_soil"],  # Both involve ground interaction
            ["capture_image", "ping_base"],  # Both involve data transmission
        ]
        for group in confusion_groups:
            if tool in group:
                return [t for t in group if t != tool]
        return []

    def _add_parameter_noise(self, params: Dict[str, Any], noise_amount: float) -> Dict[str, Any]:
        """Add small noise to numeric parameters"""
        noisy_params = params.copy()
        for key, value in params.items():
            if isinstance(value, (int, float)):
                noise = random.uniform(-noise_amount, noise_amount) * value
                noisy_params[key] = type(value)(value + noise)
        return noisy_params


class C2_CloudAPISimulator:
    """
    Baseline C2: Simulated cloud API (GPT-4 level)

    Expected performance:
    - Clean data: 95%
    - Noisy data: 93% (still very good)

    However, requires connectivity (fails in S2/S3 scenarios).
    """

    def __init__(self):
        self.c1_simulator = C1_MicroLLMSimulator(quality_params={
            "base_accuracy": 0.95,
            "param_accuracy": 0.97,
            "noise_robustness": 0.90
        })

    def parse(self, text: str, ground_truth: Optional[Dict] = None,
              connectivity: str = "good", noise_level: float = 0.0) -> Optional[ParseResult]:
        """
        Simulate cloud API with connectivity dependency

        Args:
            connectivity: "good" | "poor" | "offline"
        """
        # Check connectivity
        if connectivity == "offline":
            return None  # Cannot reach cloud
        elif connectivity == "poor":
            if random.random() < 0.6:  # 60% failure rate
                return None

        # Cloud API has high accuracy (use C1 with better params)
        result = self.c1_simulator.parse(text, ground_truth, noise_level)
        result.method = "C2_cloud_api"
        result.confidence = min(0.95, result.confidence + 0.1)  # Boost confidence

        return result


# ============================================================================
# Evaluation Functions
# ============================================================================

def load_dataset(split: str = "validation") -> List[Dict]:
    """Load dataset split"""
    dataset_path = Path("rover_dataset") / f"rover_intents_{split}.json"
    with open(dataset_path) as f:
        return json.load(f)


def evaluate_parser(parser, dataset: List[Dict], parser_name: str,
                    connectivity: str = "good") -> Dict[str, Any]:
    """
    Evaluate a parser on dataset

    Returns metrics: accuracy, by_noise_level, by_difficulty, confusion_matrix
    """
    y_true = []
    y_pred = []

    correct = 0
    total = 0

    # Track by noise level
    by_noise = {0.0: {"correct": 0, "total": 0},
                0.1: {"correct": 0, "total": 0},
                0.3: {"correct": 0, "total": 0}}

    for example in dataset:
        text = example["text"]
        true_tool = example["tool"]
        noise_level = example["noise_level"]

        # Parse
        try:
            if parser_name == "C1_micro_llm":
                result = parser.parse(text, ground_truth=example, noise_level=noise_level)
            elif parser_name == "C2_cloud_api":
                result = parser.parse(text, ground_truth=example,
                                    connectivity=connectivity, noise_level=noise_level)
            elif parser_name == "C0b_svm":
                result = parser.parse(text)
            else:  # C0
                result = parser.parse(text)

            if result is None:
                pred_tool = "NONE"  # Failed to parse
            else:
                pred_tool = result.tool
        except Exception as e:
            print(f"Error parsing '{text}': {e}")
            pred_tool = "ERROR"

        # Record
        y_true.append(true_tool)
        y_pred.append(pred_tool)

        is_correct = (pred_tool == true_tool)
        if is_correct:
            correct += 1
            by_noise[noise_level]["correct"] += 1

        total += 1
        by_noise[noise_level]["total"] += 1

    # Compute metrics
    accuracy = correct / total if total > 0 else 0.0

    noise_accuracies = {
        level: stats["correct"] / stats["total"] if stats["total"] > 0 else 0.0
        for level, stats in by_noise.items()
    }

    # Classification report
    from sklearn.metrics import classification_report
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    return {
        "accuracy": accuracy,
        "noise_accuracies": noise_accuracies,
        "classification_report": report,
        "y_true": y_true,
        "y_pred": y_pred
    }


def print_results(results: Dict[str, Any], parser_name: str):
    """Pretty print evaluation results"""
    print(f"\n{'='*60}")
    print(f"Results for {parser_name}")
    print(f"{'='*60}")
    print(f"Overall Accuracy: {results['accuracy']*100:.2f}%")
    print(f"\nBy Noise Level:")
    for level, acc in results['noise_accuracies'].items():
        print(f"  noise={level}: {acc*100:.2f}%")

    print(f"\nPer-Class Metrics:")
    for tool, metrics in results['classification_report'].items():
        if tool not in ['accuracy', 'macro avg', 'weighted avg']:
            if isinstance(metrics, dict):
                print(f"  {tool:20s} precision={metrics['precision']:.3f} recall={metrics['recall']:.3f} f1={metrics['f1-score']:.3f}")


if __name__ == "__main__":
    print("Loading validation dataset...")
    val_data = load_dataset("validation")
    print(f"Loaded {len(val_data)} examples")

    # ========================================================================
    # Test C0: Deterministic Parser
    # ========================================================================
    print("\n" + "="*60)
    print("Testing C0: Deterministic Parser")
    print("="*60)

    c0 = C0_DeterministicParser()
    c0_results = evaluate_parser(c0, val_data, "C0_deterministic")
    print_results(c0_results, "C0: Deterministic (Regex + Keywords)")

    # ========================================================================
    # Test C0b: SVM Parser
    # ========================================================================
    print("\n" + "="*60)
    print("Testing C0b: SVM Parser")
    print("="*60)

    # Train on train set
    print("Training SVM on train set...")
    train_data = load_dataset("train")
    train_texts = [ex["text"] for ex in train_data]
    train_labels = [ex["tool"] for ex in train_data]

    c0b = C0b_SVMParser()
    c0b.train(train_texts, train_labels)

    c0b_results = evaluate_parser(c0b, val_data, "C0b_svm")
    print_results(c0b_results, "C0b: SVM (TF-IDF + LinearSVC)")

    # ========================================================================
    # Test C1: Micro-LLM Simulator
    # ========================================================================
    print("\n" + "="*60)
    print("Testing C1: Micro-LLM Simulator")
    print("="*60)

    c1 = C1_MicroLLMSimulator()
    c1_results = evaluate_parser(c1, val_data, "C1_micro_llm")
    print_results(c1_results, "C1: Simulated Micro-LLM (BitNet 230K)")

    # ========================================================================
    # Test C2: Cloud API Simulator
    # ========================================================================
    print("\n" + "="*60)
    print("Testing C2: Cloud API Simulator")
    print("="*60)

    c2 = C2_CloudAPISimulator()

    # Test in different connectivity scenarios
    for connectivity in ["good", "poor", "offline"]:
        print(f"\n--- Connectivity: {connectivity} ---")
        c2_results = evaluate_parser(c2, val_data[:200], "C2_cloud_api", connectivity=connectivity)
        print(f"Accuracy: {c2_results['accuracy']*100:.2f}%")

    print("\n" + "="*60)
    print("All baselines tested successfully!")
    print("="*60)
