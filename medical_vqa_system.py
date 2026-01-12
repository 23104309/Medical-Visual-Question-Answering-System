"""
Medical Visual Question Answering System
Comparing CNN-LSTM vs VLM-based approaches
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image
import json
import os
from typing import Dict, List, Tuple, Optional
from transformers import (
    AutoModel, 
    AutoTokenizer,
    BlipProcessor, 
    BlipForQuestionAnswering,
    AutoProcessor,
    AutoModelForCausalLM
)
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# PART 1: CNN-LSTM ARCHITECTURE
# ============================================================================

class CNNEncoder(nn.Module):
    """
    CNN Encoder for extracting visual features from medical images
    Using pretrained ResNet with medical imaging adaptations
    """
    def __init__(self, embed_size=512, pretrained=True, fine_tune=True):
        super(CNNEncoder, self).__init__()
        
        # Use ResNet50 as backbone
        resnet = models.resnet50(pretrained=pretrained)
        
        # Remove the last fully connected layer
        modules = list(resnet.children())[:-1]
        self.resnet = nn.Sequential(*modules)
        
        # Add adaptive layers for medical images
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(resnet.fc.in_features, embed_size)
        self.bn = nn.BatchNorm1d(embed_size)
        self.dropout = nn.Dropout(0.5)
        
        # Fine-tuning settings
        if not fine_tune:
            for param in self.resnet.parameters():
                param.requires_grad = False
        else:
            # Fine-tune only deeper layers
            for layer in list(self.resnet.children())[:-3]:
                for param in layer.parameters():
                    param.requires_grad = False
    
    def forward(self, images):
        """Extract features from images"""
        with torch.set_grad_enabled(self.training):
            features = self.resnet(images)
        
        features = self.adaptive_pool(features)
        features = features.view(features.size(0), -1)
        features = self.fc(features)
        features = self.bn(features)
        features = self.dropout(features)
        
        return features


class QuestionEncoder(nn.Module):
    """
    LSTM-based Question Encoder for processing medical queries
    """
    def __init__(self, vocab_size, embed_size=256, hidden_size=512, 
                 num_layers=2, dropout=0.5):
        super(QuestionEncoder, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, 
                           batch_first=True, dropout=dropout if num_layers > 1 else 0,
                           bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, questions, lengths):
        """Encode questions using LSTM"""
        # Embed questions
        embedded = self.embedding(questions)
        embedded = self.dropout(embedded)
        
        # Pack sequences for efficiency
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths, batch_first=True, enforce_sorted=False
        )
        
        # Pass through LSTM
        lstm_out, (hidden, cell) = self.lstm(packed)
        
        # Unpack sequences
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)
        
        # Combine bidirectional hidden states
        hidden = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        
        return lstm_out, hidden


class AttentionMechanism(nn.Module):
    """
    Attention mechanism for combining visual and textual features
    """
    def __init__(self, visual_dim, question_dim, hidden_dim=512):
        super(AttentionMechanism, self).__init__()
        
        self.visual_proj = nn.Linear(visual_dim, hidden_dim)
        self.question_proj = nn.Linear(question_dim, hidden_dim)
        self.attention = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, visual_features, question_features):
        """Apply attention to combine features"""
        # Project features
        v_proj = self.visual_proj(visual_features).unsqueeze(1)
        q_proj = self.question_proj(question_features).unsqueeze(1)
        
        # Compute attention scores
        combined = torch.tanh(v_proj + q_proj)
        attention_scores = self.attention(combined).squeeze(-1)
        attention_weights = F.softmax(attention_scores, dim=1)
        
        # Apply attention
        attended_features = (attention_weights.unsqueeze(-1) * 
                           torch.cat([v_proj, q_proj], dim=1)).sum(dim=1)
        
        return attended_features, attention_weights


class CNN_LSTM_VQA(nn.Module):
    """
    Complete CNN-LSTM architecture for Medical VQA
    """
    def __init__(self, vocab_size, answer_size, embed_size=512, 
                 hidden_size=512, num_layers=2):
        super(CNN_LSTM_VQA, self).__init__()
        
        # Visual encoder
        self.cnn_encoder = CNNEncoder(embed_size=embed_size)
        
        # Question encoder
        self.question_encoder = QuestionEncoder(
            vocab_size, embed_size=256, hidden_size=hidden_size, 
            num_layers=num_layers
        )
        
        # Attention mechanism
        self.attention = AttentionMechanism(
            visual_dim=embed_size, 
            question_dim=hidden_size*2,  # Bidirectional LSTM
            hidden_dim=512
        )
        
        # Answer prediction layers
        self.fc1 = nn.Linear(512, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, answer_size)
        
        self.dropout = nn.Dropout(0.5)
        self.bn1 = nn.BatchNorm1d(1024)
        self.bn2 = nn.BatchNorm1d(512)
        
    def forward(self, images, questions, lengths):
        """Forward pass through the model"""
        # Extract visual features
        visual_features = self.cnn_encoder(images)
        
        # Encode questions
        lstm_out, question_features = self.question_encoder(questions, lengths)
        
        # Apply attention
        combined_features, attention_weights = self.attention(
            visual_features, question_features
        )
        
        # Predict answer
        x = self.fc1(combined_features)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        answer_logits = self.fc3(x)
        
        return answer_logits, attention_weights


# ============================================================================
# PART 2: VLM-BASED ARCHITECTURE
# ============================================================================

class MedicalVLMAdapter(nn.Module):
    """
    Adapter layer for fine-tuning VLM models on medical data
    """
    def __init__(self, input_dim, hidden_dim=256, output_dim=None):
        super(MedicalVLMAdapter, self).__init__()
        
        output_dim = output_dim or input_dim
        
        self.down_proj = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.GELU()
        self.up_proj = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        residual = x
        x = self.down_proj(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.up_proj(x)
        return x + residual if x.shape == residual.shape else x


class VLM_MedicalVQA(nn.Module):
    """
    Vision-Language Model based Medical VQA
    Using state-of-the-art pretrained models with medical adaptations
    """
    def __init__(self, model_name="Salesforce/blip-vqa-base", 
                 num_answers=1000, use_adapter=True):
        super(VLM_MedicalVQA, self).__init__()
        
        self.model_name = model_name
        self.use_adapter = use_adapter
        
        # Load pretrained VLM
        if "blip" in model_name.lower():
            self.processor = BlipProcessor.from_pretrained(model_name)
            self.model = BlipForQuestionAnswering.from_pretrained(model_name)
            hidden_size = self.model.config.text_config.hidden_size
        else:
            # Support for other VLMs like LLaVA, Qwen-VL, etc.
            self.processor = AutoProcessor.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, 
                torch_dtype=torch.float16,
                device_map="auto"
            )
            hidden_size = self.model.config.hidden_size
        
        # Add medical domain adapters
        if use_adapter:
            self.medical_adapter = MedicalVLMAdapter(
                input_dim=hidden_size,
                hidden_dim=256,
                output_dim=hidden_size
            )
        
        # Classification head for closed-ended questions
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_answers)
        )
        
        # Freeze base model parameters for efficient fine-tuning
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Unfreeze last few layers
        if hasattr(self.model, 'text_decoder'):
            for layer in self.model.text_decoder.bert.encoder.layer[-2:]:
                for param in layer.parameters():
                    param.requires_grad = True
    
    def forward(self, images, questions, answer_type='open'):
        """
        Forward pass through VLM
        answer_type: 'open' for open-ended, 'closed' for closed-ended
        """
        # Process inputs
        inputs = self.processor(
            images=images, 
            text=questions, 
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(images.device)
        
        # Get model outputs
        with torch.cuda.amp.autocast():
            outputs = self.model(**inputs, output_hidden_states=True)
        
        if answer_type == 'closed':
            # Use hidden states for classification
            hidden_states = outputs.hidden_states[-1] if hasattr(outputs, 'hidden_states') else outputs.decoder_hidden_states[-1]
            
            # Apply medical adapter if enabled
            if self.use_adapter:
                hidden_states = self.medical_adapter(hidden_states)
            
            # Pool hidden states
            pooled_output = hidden_states.mean(dim=1)
            
            # Classify
            logits = self.classifier(pooled_output)
            return logits
        
        else:  # open-ended
            # Generate answer
            generated_ids = self.model.generate(
                **inputs,
                max_length=50,
                num_beams=3,
                temperature=0.7,
                do_sample=True,
                top_p=0.9
            )
            
            generated_text = self.processor.batch_decode(
                generated_ids, 
                skip_special_tokens=True
            )
            
            return generated_text


# ============================================================================
# PART 3: DATASET AND DATA LOADING
# ============================================================================

class MedicalVQADataset(Dataset):
    """
    Dataset class for Medical VQA
    Supports multiple medical imaging modalities and question types
    """
    def __init__(self, data_path, vocab_path, transform=None, 
                 question_type='all', max_seq_length=20):
        self.data_path = data_path
        self.transform = transform or self.get_default_transform()
        self.question_type = question_type
        self.max_seq_length = max_seq_length
        
        # Load data
        with open(data_path, 'r') as f:
            self.data = json.load(f)
        
        # Load vocabulary
        with open(vocab_path, 'r') as f:
            self.vocab = json.load(f)
        
        self.vocab_size = len(self.vocab['word2idx'])
        self.answer_size = len(self.vocab['answer2idx'])
        
        # Filter by question type if specified
        if question_type != 'all':
            self.data = [d for d in self.data if d['question_type'] == question_type]
    
    def get_default_transform(self):
        """Default image transformations for medical images"""
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def tokenize_question(self, question):
        """Convert question to token indices"""
        tokens = question.lower().split()
        indices = []
        
        for token in tokens[:self.max_seq_length]:
            idx = self.vocab['word2idx'].get(token, self.vocab['word2idx']['<UNK>'])
            indices.append(idx)
        
        # Pad or truncate
        if len(indices) < self.max_seq_length:
            indices += [self.vocab['word2idx']['<PAD>']] * (self.max_seq_length - len(indices))
        
        return torch.tensor(indices), len(tokens)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Load and transform image
        image = Image.open(item['image_path']).convert('RGB')
        if self.transform:
            image = self.transform(image)
        
        # Process question
        question_indices, question_length = self.tokenize_question(item['question'])
        
        # Process answer
        answer_idx = self.vocab['answer2idx'].get(
            item['answer'], 
            self.vocab['answer2idx']['<UNK>']
        )
        
        return {
            'image': image,
            'question': question_indices,
            'question_length': question_length,
            'answer': answer_idx,
            'question_type': item.get('question_type', 'unknown'),
            'raw_question': item['question'],
            'raw_answer': item['answer']
        }


# ============================================================================
# PART 4: TRAINING AND EVALUATION
# ============================================================================

class MedicalVQATrainer:
    """
    Trainer class for both CNN-LSTM and VLM models
    """
    def __init__(self, model, device, learning_rate=1e-4, 
                 weight_decay=1e-5, warmup_steps=1000):
        self.model = model.to(device)
        self.device = device
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=learning_rate, 
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=10, T_mult=2
        )
        
        # Loss functions
        self.criterion = nn.CrossEntropyLoss()
        
        # Metrics tracking
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
    
    def train_epoch(self, dataloader, epoch):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, batch in enumerate(dataloader):
            # Move to device
            images = batch['image'].to(self.device)
            questions = batch['question'].to(self.device)
            lengths = batch['question_length']
            answers = batch['answer'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            if isinstance(self.model, CNN_LSTM_VQA):
                outputs, attention = self.model(images, questions, lengths)
            else:  # VLM model
                outputs = self.model(images, batch['raw_question'], answer_type='closed')
            
            # Compute loss
            loss = self.criterion(outputs, answers)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Track metrics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += answers.size(0)
            correct += predicted.eq(answers).sum().item()
            
            # Log progress
            if batch_idx % 10 == 0:
                print(f'Epoch: {epoch} [{batch_idx}/{len(dataloader)}] '
                      f'Loss: {loss.item():.4f} '
                      f'Acc: {100.*correct/total:.2f}%')
        
        avg_loss = total_loss / len(dataloader)
        accuracy = 100. * correct / total
        
        self.train_losses.append(avg_loss)
        self.train_accuracies.append(accuracy)
        
        return avg_loss, accuracy
    
    def validate(self, dataloader):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        question_type_metrics = {
            'closed': {'correct': 0, 'total': 0},
            'open': {'correct': 0, 'total': 0}
        }
        
        with torch.no_grad():
            for batch in dataloader:
                images = batch['image'].to(self.device)
                questions = batch['question'].to(self.device)
                lengths = batch['question_length']
                answers = batch['answer'].to(self.device)
                question_types = batch['question_type']
                
                # Forward pass
                if isinstance(self.model, CNN_LSTM_VQA):
                    outputs, _ = self.model(images, questions, lengths)
                else:  # VLM model
                    outputs = self.model(images, batch['raw_question'], answer_type='closed')
                
                # Compute loss
                loss = self.criterion(outputs, answers)
                total_loss += loss.item()
                
                # Compute accuracy
                _, predicted = outputs.max(1)
                total += answers.size(0)
                correct += predicted.eq(answers).sum().item()
                
                # Track per question type
                for i, q_type in enumerate(question_types):
                    q_type = 'closed' if 'closed' in q_type.lower() else 'open'
                    question_type_metrics[q_type]['total'] += 1
                    if predicted[i] == answers[i]:
                        question_type_metrics[q_type]['correct'] += 1
        
        avg_loss = total_loss / len(dataloader)
        accuracy = 100. * correct / total
        
        self.val_losses.append(avg_loss)
        self.val_accuracies.append(accuracy)
        
        # Calculate per-type accuracies
        for q_type in question_type_metrics:
            if question_type_metrics[q_type]['total'] > 0:
                acc = 100. * question_type_metrics[q_type]['correct'] / question_type_metrics[q_type]['total']
                print(f'{q_type.capitalize()} Questions Accuracy: {acc:.2f}%')
        
        return avg_loss, accuracy, question_type_metrics


class PerformanceEvaluator:
    """
    Comprehensive evaluation metrics for Medical VQA models
    """
    def __init__(self):
        self.metrics = {
            'accuracy': [],
            'precision': [],
            'recall': [],
            'f1_score': [],
            'bleu_scores': [],
            'inference_time': [],
            'model_size': [],
            'memory_usage': []
        }
    
    def calculate_classification_metrics(self, predictions, ground_truth):
        """Calculate classification metrics for closed-ended questions"""
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support
        
        accuracy = accuracy_score(ground_truth, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            ground_truth, predictions, average='weighted'
        )
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
    
    def calculate_generation_metrics(self, generated_answers, reference_answers):
        """Calculate generation metrics for open-ended questions"""
        from nltk.translate.bleu_score import sentence_bleu
        from nltk.tokenize import word_tokenize
        import nltk
        
        # Download required NLTK data
        try:
            nltk.download('punkt', quiet=True)
        except:
            pass
        
        bleu_scores = []
        for gen, ref in zip(generated_answers, reference_answers):
            reference = [word_tokenize(ref.lower())]
            candidate = word_tokenize(gen.lower())
            score = sentence_bleu(reference, candidate)
            bleu_scores.append(score)
        
        return np.mean(bleu_scores)
    
    def measure_inference_speed(self, model, dataloader, device):
        """Measure inference speed"""
        import time
        
        model.eval()
        times = []
        
        with torch.no_grad():
            for batch in dataloader:
                images = batch['image'].to(device)
                
                start_time = time.time()
                if isinstance(model, CNN_LSTM_VQA):
                    questions = batch['question'].to(device)
                    lengths = batch['question_length']
                    _ = model(images, questions, lengths)
                else:
                    _ = model(images, batch['raw_question'], answer_type='closed')
                end_time = time.time()
                
                times.append(end_time - start_time)
        
        return np.mean(times)
    
    def get_model_size(self, model):
        """Calculate model size in MB"""
        param_size = 0
        for param in model.parameters():
            param_size += param.nelement() * param.element_size()
        
        buffer_size = 0
        for buffer in model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        
        size_mb = (param_size + buffer_size) / 1024 / 1024
        return size_mb
    
    def compare_models(self, cnn_lstm_results, vlm_results):
        """Generate comprehensive comparison between models"""
        comparison = {
            'CNN-LSTM': cnn_lstm_results,
            'VLM': vlm_results,
            'comparison': {
                'accuracy_diff': vlm_results['accuracy'] - cnn_lstm_results['accuracy'],
                'speed_ratio': cnn_lstm_results['inference_time'] / vlm_results['inference_time'],
                'size_ratio': vlm_results['model_size'] / cnn_lstm_results['model_size']
            }
        }
        
        return comparison


# ============================================================================
# PART 5: MAIN EXECUTION AND COMPARISON
# ============================================================================

def create_sample_data(num_samples=1000):
    """Create sample dataset structure for demonstration"""
    import random
    
    # Sample vocabulary
    vocab = {
        'word2idx': {
            '<PAD>': 0, '<UNK>': 1, '<START>': 2, '<END>': 3,
            'what': 4, 'is': 5, 'the': 6, 'diagnosis': 7,
            'abnormality': 8, 'where': 9, 'how': 10, 'many': 11,
            'lesions': 12, 'visible': 13, 'treatment': 14
        },
        'answer2idx': {
            '<UNK>': 0, 'pneumonia': 1, 'normal': 2, 'fracture': 3,
            'tumor': 4, 'yes': 5, 'no': 6, 'left': 7, 'right': 8,
            'bilateral': 9, 'one': 10, 'two': 11, 'multiple': 12
        }
    }
    
    # Sample data
    data = []
    question_types = ['closed-ended', 'open-ended']
    sample_questions = [
        "What is the diagnosis?",
        "Is there any abnormality?",
        "Where is the lesion located?",
        "How many lesions are visible?",
        "What treatment is recommended?"
    ]
    
    for i in range(num_samples):
        data.append({
            'image_path': f'sample_image_{i}.jpg',
            'question': random.choice(sample_questions),
            'answer': random.choice(list(vocab['answer2idx'].keys())[1:]),
            'question_type': random.choice(question_types)
        })
    
    return data, vocab


def run_comparison_experiment(data_path=None, epochs=10, batch_size=32):
    """
    Run complete comparison experiment between CNN-LSTM and VLM approaches
    """
    print("="*80)
    print("MEDICAL VQA MODEL COMPARISON EXPERIMENT")
    print("="*80)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create sample data if not provided
    if not data_path:
        print("\nCreating sample dataset...")
        train_data, vocab = create_sample_data(800)
        val_data, _ = create_sample_data(200)
        
        # Save to temporary files
        with open('/tmp/train_data.json', 'w') as f:
            json.dump(train_data, f)
        with open('/tmp/val_data.json', 'w') as f:
            json.dump(val_data, f)
        with open('/tmp/vocab.json', 'w') as f:
            json.dump(vocab, f)
        
        train_path = '/tmp/train_data.json'
        val_path = '/tmp/val_data.json'
        vocab_path = '/tmp/vocab.json'
    else:
        train_path = f"{data_path}/train.json"
        val_path = f"{data_path}/val.json"
        vocab_path = f"{data_path}/vocab.json"
    
    # Create datasets
    print("\nLoading datasets...")
    train_dataset = MedicalVQADataset(train_path, vocab_path)
    val_dataset = MedicalVQADataset(val_path, vocab_path)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize models
    print("\n" + "="*80)
    print("TRAINING CNN-LSTM MODEL")
    print("="*80)
    
    cnn_lstm_model = CNN_LSTM_VQA(
        vocab_size=train_dataset.vocab_size,
        answer_size=train_dataset.answer_size,
        embed_size=512,
        hidden_size=512,
        num_layers=2
    )
    
    cnn_lstm_trainer = MedicalVQATrainer(cnn_lstm_model, device)
    
    # Train CNN-LSTM
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        train_loss, train_acc = cnn_lstm_trainer.train_epoch(train_loader, epoch)
        val_loss, val_acc, val_metrics = cnn_lstm_trainer.validate(val_loader)
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
    
    print("\n" + "="*80)
    print("TRAINING VLM-BASED MODEL")
    print("="*80)
    
    vlm_model = VLM_MedicalVQA(
        model_name="Salesforce/blip-vqa-base",
        num_answers=train_dataset.answer_size,
        use_adapter=True
    )
    
    vlm_trainer = MedicalVQATrainer(vlm_model, device, learning_rate=5e-5)
    
    # Train VLM
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        train_loss, train_acc = vlm_trainer.train_epoch(train_loader, epoch)
        val_loss, val_acc, val_metrics = vlm_trainer.validate(val_loader)
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
    
    # Performance evaluation
    print("\n" + "="*80)
    print("PERFORMANCE COMPARISON")
    print("="*80)
    
    evaluator = PerformanceEvaluator()
    
    # Measure model sizes
    cnn_lstm_size = evaluator.get_model_size(cnn_lstm_model)
    vlm_size = evaluator.get_model_size(vlm_model)
    
    # Measure inference speeds
    cnn_lstm_speed = evaluator.measure_inference_speed(cnn_lstm_model, val_loader, device)
    vlm_speed = evaluator.measure_inference_speed(vlm_model, val_loader, device)
    
    print("\nModel Comparison Results:")
    print("-" * 50)
    print(f"CNN-LSTM Model:")
    print(f"  - Final Validation Accuracy: {cnn_lstm_trainer.val_accuracies[-1]:.2f}%")
    print(f"  - Model Size: {cnn_lstm_size:.2f} MB")
    print(f"  - Inference Speed: {cnn_lstm_speed:.4f} seconds/batch")
    
    print(f"\nVLM-Based Model:")
    print(f"  - Final Validation Accuracy: {vlm_trainer.val_accuracies[-1]:.2f}%")
    print(f"  - Model Size: {vlm_size:.2f} MB")
    print(f"  - Inference Speed: {vlm_speed:.4f} seconds/batch")
    
    print("\nRelative Performance:")
    print(f"  - Accuracy Improvement (VLM vs CNN-LSTM): "
          f"{vlm_trainer.val_accuracies[-1] - cnn_lstm_trainer.val_accuracies[-1]:.2f}%")
    print(f"  - Speed Ratio (CNN-LSTM/VLM): {cnn_lstm_speed/vlm_speed:.2f}x")
    print(f"  - Size Ratio (VLM/CNN-LSTM): {vlm_size/cnn_lstm_size:.2f}x")
    
    return {
        'cnn_lstm': {
            'accuracy': cnn_lstm_trainer.val_accuracies[-1],
            'size': cnn_lstm_size,
            'speed': cnn_lstm_speed
        },
        'vlm': {
            'accuracy': vlm_trainer.val_accuracies[-1],
            'size': vlm_size,
            'speed': vlm_speed
        }
    }


if __name__ == "__main__":
    # Run the comparison experiment
    results = run_comparison_experiment(epochs=5, batch_size=16)
    
    print("\n" + "="*80)
    print("EXPERIMENT COMPLETE")
    print("="*80)
