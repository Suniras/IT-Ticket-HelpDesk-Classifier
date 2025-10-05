from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import nltk
from datetime import datetime

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

app = Flask(__name__)

# Load models and preprocessors
print("Loading models...")
try:
    # Load Word2Vec model
    w2v_model = Word2Vec.load("word2vec_model.bin")
    print("✓ Word2Vec model loaded")
    
    # Load classifier
    with open('classifier_model.pkl', 'rb') as f:
        classifier = pickle.load(f)
    print("✓ Classifier loaded")
    
    # Load preprocessing components
    with open('preprocessing.pkl', 'rb') as f:
        preprocess_data = pickle.load(f)
        stop_words = preprocess_data['stop_words']
        stemmer = preprocess_data['stemmer']
        model_name = preprocess_data['model_name']
        use_tfidf = preprocess_data['use_tfidf']
    print(f"✓ Preprocessing loaded (Model: {model_name})")
    
    # Load TF-IDF if needed
    tfidf_vectorizer = None
    if use_tfidf:
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            tfidf_vectorizer = pickle.load(f)
        print("✓ TF-IDF vectorizer loaded")
    
    print("\nAll models loaded successfully!")
    
except Exception as e:
    print(f"Error loading models: {e}")
    print("Please ensure all model files are in the same directory as app.py")


class TicketClassifier:
    """Classifier for IT helpdesk tickets"""
    
    def __init__(self, w2v_model, classifier, stop_words, stemmer, 
                 use_tfidf=False, tfidf_vectorizer=None):
        self.w2v_model = w2v_model
        self.classifier = classifier
        self.stop_words = stop_words
        self.stemmer = stemmer
        self.use_tfidf = use_tfidf
        self.tfidf_vectorizer = tfidf_vectorizer
    
    def preprocess_text(self, text):
        """Preprocess and tokenize text"""
        text = str(text).lower()
        tokens = word_tokenize(text)
        tokens = [self.stemmer.stem(word) for word in tokens 
                 if word.isalpha() and word not in self.stop_words]
        return tokens
    
    def document_vector(self, tokens):
        """Convert tokens to document vector using Word2Vec"""
        word_vectors = [self.w2v_model.wv[word] for word in tokens 
                       if word in self.w2v_model.wv.key_to_index]
        if not word_vectors:
            return np.zeros(self.w2v_model.vector_size)
        return np.mean(word_vectors, axis=0)
    
    def predict(self, ticket_text):
        """Predict ticket category and confidence"""
        if not ticket_text or ticket_text.strip() == "":
            return None, None, "Please enter a ticket description"
        
        try:
            tokens = self.preprocess_text(ticket_text)
            
            if not tokens:
                return None, None, "Ticket description too short or contains no valid words"
            
            # Use appropriate vectorization method
            if self.use_tfidf:
                text = ' '.join(tokens)
                vector = self.tfidf_vectorizer.transform([text])
            else:
                vector = self.document_vector(tokens).reshape(1, -1)
            
            # Make prediction
            category = self.classifier.predict(vector)[0]
            
            # Get confidence if available
            if hasattr(self.classifier, 'predict_proba'):
                proba = self.classifier.predict_proba(vector)[0]
                confidence = float(np.max(proba) * 100)
                
                # Get top 3 predictions
                top_indices = np.argsort(proba)[-3:][::-1]
                all_classes = self.classifier.classes_
                top_predictions = [
                    {
                        'category': all_classes[idx],
                        'confidence': float(proba[idx] * 100)
                    }
                    for idx in top_indices
                ]
            else:
                confidence = None
                top_predictions = [{'category': category, 'confidence': None}]
            
            return category, confidence, None, top_predictions
            
        except Exception as e:
            return None, None, f"Error processing ticket: {str(e)}", None


# Initialize classifier
ticket_classifier = TicketClassifier(
    w2v_model, 
    classifier, 
    stop_words, 
    stemmer,
    use_tfidf=use_tfidf,
    tfidf_vectorizer=tfidf_vectorizer
)


@app.route('/')
def home():
    """Render home page"""
    return render_template('index.html', model_name=model_name)


@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        data = request.get_json()
        ticket_text = data.get('ticket_text', '')
        
        category, confidence, error, top_predictions = ticket_classifier.predict(ticket_text)
        
        if error:
            return jsonify({
                'success': False,
                'error': error
            }), 400
        
        response = {
            'success': True,
            'prediction': {
                'category': category,
                'confidence': round(confidence, 2) if confidence else None,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'model': model_name
            },
            'top_predictions': top_predictions
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Handle batch prediction requests"""
    try:
        data = request.get_json()
        tickets = data.get('tickets', [])
        
        if not tickets:
            return jsonify({
                'success': False,
                'error': 'No tickets provided'
            }), 400
        
        results = []
        for ticket in tickets:
            category, confidence, error, _ = ticket_classifier.predict(ticket)
            results.append({
                'text': ticket[:100] + '...' if len(ticket) > 100 else ticket,
                'category': category if not error else 'Error',
                'confidence': round(confidence, 2) if confidence and not error else None,
                'error': error
            })
        
        return jsonify({
            'success': True,
            'results': results,
            'total': len(results)
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/about')
def about():
    """Render about page"""
    return render_template('about.html', model_name=model_name)


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)