# uploaded = files.upload()

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# Load the dataset
df_clinical = pd.read_csv("Drug_safty_medical_dataset_100k.csv")
print("Data loaded successfully. Head of the dataset:")
print(df_clinical.head())
________________________________________
Step 2: Data Preprocessing and Feature Engineering
We prepare the patient data for the predictive model by converting categorical text features into numerical values.
Python
# Select features relevant for a simple prediction model
features = ['age', 'weight', 'height', 'gender', 'blood_group', 'allergy_prediction']
df_model = df_clinical[features].copy()

# 1. Handle Categorical Features using Label Encoding
le = LabelEncoder()
df_model['gender_encoded'] = le.fit_transform(df_model['gender'])
df_model['blood_group_encoded'] = le.fit_transform(df_model['blood_group'])

# 2. Define Features (X) and Target (y)
X = df_model[['age', 'weight', 'height', 'gender_encoded', 'blood_group_encoded']]
y = df_model['allergy_prediction']

# 3. Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTraining set size: {len(X_train)} samples")
print(f"Testing set size: {len(X_test)} samples")
________________________________________
Step 3: Train and Evaluate the Safety Classification Model
We use a Random Forest Classifier to build the model that predicts the likelihood of an allergic reaction (simulating the safety check).
Python
# 1. Initialize the Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

# 2. Train the model
print("\nTraining the Random Forest Classifier...")
model.fit(X_train, y_train)
print("Training complete.")

# 3. Make predictions on the test set
y_pred = model.predict(X_test)

# 4. Evaluate the model's performance
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(report)

# This model can now be deployed in the SMA backend to offer safety predictions
# before a prescription is finalized.
________________________________________
Part 2: Medication Safety (Conceptual RAG System)
This part demonstrates the core RAG logic using open-source libraries. It simulates how the system retrieves evidence from the "Knowledge Base" (SPCs) and uses it to answer a query.
Step 4: RAG Setup (Vectorization and Retrieval)
We use sentence-transformers for creating numerical embeddings and faiss for efficient vector search.
Python
# 1. Install RAG-specific libraries (requires FAISS for efficient indexing)
!pip install sentence-transformers faiss-cpu

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# 2. Simulate the Knowledge Base (official SPC Documents)
# In a real implementation, these would be hundreds of complex PDF/XML files.
SPC_DOCUMENTS = [
    "Paracetamol (Acetaminophen) is mainly metabolized by the liver. Concurrent use of alcohol increases the risk of hepatotoxicity. Maximum dose is 4000mg/day.",
    "Amlodipine is a calcium channel blocker used for hypertension. Do not use with Simvastatin doses exceeding 20mg/day due to increased risk of rhabdomyolysis.",
    "Insulin Glargine is a long-acting insulin. Monitor blood glucose closely when starting or stopping any other medication, especially corticosteroids or diuretics.",
    "Iron supplements should be taken on an empty stomach for maximum absorption. Avoid taking them within 2 hours of dairy products or antacids, as they significantly reduce absorption.",
    "Metformin is a common drug for Type 2 Diabetes. It should be temporarily discontinued before any procedure involving iodinated contrast agents (e.g., CT scan) to prevent lactic acidosis."
]

# 3. Initialize the Embedding Model (semantic vectorizer)
# The paper mentions all-MiniLM-L6-v2, which is an efficient choice.
model = SentenceTransformer('all-MiniLM-L6-v2')

# 4. Encode the Knowledge Base into Vectors
# This creates the vector database (the Index).
document_embeddings = model.encode(SPC_DOCUMENTS)
d = document_embeddings.shape[1] # Dimension of vectors

# 5. Create a FAISS Index (Efficient Search Structure)
index = faiss.IndexFlatL2(d)
index.add(document_embeddings)

print(f"\nSPC Knowledge Base indexed with {index.ntotal} documents.")

________________________________________
Step 5: Query and Retrieval (Simulating Decision Support)
When a doctor prescribes a drug, the system converts their request into a query and retrieves the relevant SPC documents (the 'R' in RAG).
Python
# 1. Define a Query Function
def retrieve_safety_information(query_text, k=2):
    """Encodes the query and searches the FAISS index for the top k relevant documents."""
    # Encode the user's query
    query_vector = model.encode(query_text)
    query_vector = np.expand_dims(query_vector, axis=0) # Add batch dimension

    # Search the index
    distances, indices = index.search(query_vector, k)

    # Retrieve and print the content
    print(f"\n--- Decision Support Query: '{query_text}' ---")
    retrieved_content = []
    for i, doc_index in enumerate(indices[0]):
        content = SPC_DOCUMENTS[doc_index]
        retrieved_content.append(content)
        print(f"[{i+1}] Retrieved Document (Evidence): {content}")

    return retrieved_content

# 2. Simulate a Real-Time Prescription Check
# The doctor prescribes Iron and the system checks for interactions.
doctor_query = "What precautions should be taken when prescribing Iron supplements?"
retrieved_docs = retrieve_safety_information(doctor_query)

# 3. Simulate a Drug-to-Drug Interaction Check
doctor_query_2 = "Is it safe to prescribe Amlodipine with Simvastatin?"
retrieve_safety_information(doctor_query_2)
