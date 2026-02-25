import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.metrics import accuracy_score, recall_score
warnings.filterwarnings('ignore')

# Configuration de la page
st.set_page_config(
    page_title="Prédiction du Diabète",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Titre principal
st.title("🏥PreDia : Application de Prédiction du Diabète")
st.markdown("""
Cette application utilise l'intelligence artificielle pour prédire le risque de diabète 
à partir des informations médicales d'un patient.
""")

# Sidebar pour la navigation
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3067/3067256.png", width=100)
    st.title("Navigation")
    page = st.radio(
        "Choisir une section:",
        ["🏠 Accueil", "📊 Prédiction"]
    )
    
    
    st.markdown("---")
    st.markdown("### Informations")
    st.info(
        "⚠️ **Avertissement** : Cette application est destinée à des fins éducatives "
        "et ne remplace pas un diagnostic médical professionnel."
    )
    prediction_threshold = 0.25


# Fonction pour charger le modèle
@st.cache_resource
def load_model():
    """Charge le modèle entraîné et le scaler"""
    try:
        # Essayer de charger le dernier modèle sauvegardé
        import glob
        model_files = glob.glob("results/best_model_*.pkl")
        scaler_files = glob.glob("results/scaler_*.pkl")
        
        if model_files and scaler_files:
            latest_model = max(model_files, key=lambda x: x.split('_')[-1])
            latest_scaler = max(scaler_files, key=lambda x: x.split('_')[-1])
            
            with open(latest_model, 'rb') as f:
                model = pickle.load(f)
            
            with open(latest_scaler, 'rb') as f:
                scaler = pickle.load(f)
            
            # Charger les features
            results_files = glob.glob("results/results_*.json")
            if results_files:
                latest_results = max(results_files, key=lambda x: x.split('_')[-1])
                with open(latest_results, 'r') as f:
                    results = json.load(f)
                features = results['data_info']['features']
            else:
                features = [
                    'age', 'glucose', 'bmi', 'systolic_bp', 'diastolic_bp',
                    'pulse_rate', 'family_diabetes', 'hypertensive',
                    'family_hypertension', 'cardiovascular_disease', 'stroke', 'gender_encoded'
                ]
            
            return model, scaler, features, True
        else:
            st.warning("Aucun modèle trouvé. Utilisation du modèle par défaut.")
            return None, None, None, False
    except Exception as e:
        st.error(f"Erreur lors du chargement du modèle : {e}")
        return None, None, None, False

# Page d'accueil
if page == "🏠 Accueil":
    model, scaler, features, model_loaded = load_model()
    df = pd.read_csv("DiabetesDataset_clean.csv")
    if model_loaded:
    # --- Préparation du dataset ---
        X = df[features]
        y = df["diabetic_encoded"]

        # Normalisation
        X_scaled = scaler.transform(X)

        # Prédictions
        y_pred_proba = model.predict_proba(X_scaled)[:, 1]
        y_pred = (y_pred_proba >= prediction_threshold).astype(int)

        # --- Calculs ---
        accuracy = accuracy_score(y, y_pred) * 100
        recall = recall_score(y, y_pred) * 100
        nb_patients = len(df)

    else:
        accuracy = None
        recall = None
        nb_patients = len(df)
    st.header("Bienvenue dans l'application de prédiction du diabète")
    
    col1, col2, col3 = st.columns(3)

    with col1:
        if accuracy is not None:
            st.metric("Précision du modèle", f"{accuracy:.1f}%")
        else:
            st.metric("Précision du modèle", "N/A")
        st.caption("Basé sur les données réelles")

    with col2:
        if recall is not None:
            st.metric("Taux de détection", f"{recall:.1f}%")
        else:
            st.metric("Taux de détection", "N/A")
        st.caption("Capacité à identifier les vrais diabétiques")

    with col3:
        st.metric("Patients analysés", f"{nb_patients:,}")
        st.caption("Données cliniques réelles")

    
    st.markdown("---")
    
    st.subheader("📋 Comment utiliser cette application")
    
    with st.expander("Étape par étape"):
        st.markdown("""
        1. **Accédez à la section 'Prédiction'** dans la barre latérale
        2. **Remplissez le formulaire** avec les informations du patient
        3. **Cliquez sur 'Prédire le risque'** pour obtenir l'analyse
        4. **Consultez les résultats détaillés** et les recommandations
        """)
    
    st.subheader("🎯 Objectifs de l'application")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🩺 Pour les professionnels de santé
        - Aide au diagnostic précoce
        - Identification des patients à risque
        - Support à la décision clinique
        - Suivi des facteurs de risque
        """)
    
    with col2:
        st.markdown("""
        ### 📊 Pour les patients
        - Sensibilisation au diabète
        - Compréhension des facteurs de risque
        - Motivation pour des changements de mode de vie
        - Suivi personnel de santé
        """)
    
    st.markdown("---")
    st.subheader("⚠️ Limitations importantes")
    st.warning("""
    Cette application ne doit **PAS** être utilisée comme seul outil de diagnostic.
    
    Consultez **toujours** un professionnel de santé qualifié pour:
    - Un diagnostic médical définitif
    - Un plan de traitement personnalisé
    - Des conseils médicaux spécifiques
    - La gestion continue de votre santé
    """)

# Page de prédiction
elif page == "📊 Prédiction":
    st.header("📊 Prédiction du risque de diabète")
    
    # Charger le modèle
    model, scaler, features, model_loaded = load_model()
    
    if not model_loaded:
        st.error("""
        ⚠️ Modèle non trouvé. Veuillez d'abord entraîner le modèle en exécutant le script principal.
        
        Pour utiliser cette application:
        1. Exécutez d'abord le script d'entraînement complet
        2. Assurez-vous que les fichiers sont sauvegardés dans le dossier 'results/'
        3. Rechargez cette application
        """)
        
        # Mode démo avec valeurs par défaut
        st.info("Mode démo activé - Utilisation de valeurs par défaut")
        features = [
            'age', 'glucose', 'bmi', 'systolic_bp', 'diastolic_bp',
            'pulse_rate', 'family_diabetes', 'hypertensive',
            'family_hypertension', 'cardiovascular_disease', 'stroke', 'gender_encoded'
        ]
    
    # Formulaire de saisie
    with st.form("patient_form"):
        st.subheader("📝 Informations du patient")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Informations démographiques
            st.markdown("### 👤 Démographie")
            age = st.number_input(
                "Âge (années)",
                min_value=18,
                max_value=120,
                value=45,
                help="Âge du patient en années"
            )
            
            gender = st.selectbox(
                "Genre",
                options=["Homme", "Femme"],
                index=0,
                help="Genre du patient"
            )
            gender_encoded = 1 if gender == "Homme" else 0
            
            height = st.number_input(
                "Taille (mètres)",
                min_value=1.0,
                max_value=2.5,
                value=1.75,
                step=0.01,
                format="%.2f",
                help="Taille en mètres"
            )
            
            weight = st.number_input(
                "Poids (kg)",
                min_value=30.0,
                max_value=200.0,
                value=75.0,
                step=0.1,
                format="%.1f",
                help="Poids en kilogrammes"
            )
            
            # Calcul du BMI
            if height > 0:
                bmi = weight / (height ** 2)
                st.metric("IMC (BMI)", f"{bmi:.1f}")
            else:
                bmi = 25.0
        
        with col2:
            # Mesures médicales
            st.markdown("### 🩺 Mesures cliniques")
            
            glucose = st.number_input(
                "Glucose (mmol/L)",
                min_value=2.0,
                max_value=30.0,
                value=5.5,
                step=0.1,
                format="%.1f",
                help="Taux de glucose sanguin"
            )
            
            systolic_bp = st.number_input(
                "Pression systolique (mmHg)",
                min_value=80,
                max_value=250,
                value=120,
                help="Pression artérielle systolique"
            )
            
            diastolic_bp = st.number_input(
                "Pression diastolique (mmHg)",
                min_value=40,
                max_value=150,
                value=80,
                help="Pression artérielle diastolique"
            )
            
            pulse_rate = st.number_input(
                "Fréquence cardiaque (bpm)",
                min_value=40,
                max_value=180,
                value=72,
                help="Battements par minute"
            )
        
        with col3:
            # Antécédents médicaux
            st.markdown("### 📋 Antécédents médicaux")
            
            family_diabetes = st.selectbox(
                "Antécédents familiaux de diabète",
                options=["Non", "Oui"],
                index=0,
                help="Diabète dans la famille proche"
            )
            family_diabetes_encoded = 1 if family_diabetes == "Oui" else 0
            
            hypertensive = st.selectbox(
                "Hypertension",
                options=["Non", "Oui"],
                index=0,
                help="Patient hypertendu"
            )
            hypertensive_encoded = 1 if hypertensive == "Oui" else 0
            
            family_hypertension = st.selectbox(
                "Antécédents familiaux d'hypertension",
                options=["Non", "Oui"],
                index=0
            )
            family_hypertension_encoded = 1 if family_hypertension == "Oui" else 0
            
            cardiovascular_disease = st.selectbox(
                "Maladie cardiovasculaire",
                options=["Non", "Oui"],
                index=0
            )
            cardiovascular_encoded = 1 if cardiovascular_disease == "Oui" else 0
            
            stroke = st.selectbox(
                "AVC (Accident Vasculaire Cérébral)",
                options=["Non", "Oui"],
                index=0
            )
            stroke_encoded = 1 if stroke == "Oui" else 0
        
        # Bouton de soumission
        submitted = st.form_submit_button(
            "🔍 Prédire le risque de diabète",
            use_container_width=True,
            type="primary"
        )
    
    # Traitement après soumission
    if submitted:
        st.markdown("---")
        st.subheader("📊 Résultats de la prédiction")
        
        # Préparation des données
        patient_data = {
            'age': age,
            'glucose': glucose,
            'bmi': bmi,
            'systolic_bp': systolic_bp,
            'diastolic_bp': diastolic_bp,
            'pulse_rate': pulse_rate,
            'family_diabetes': family_diabetes_encoded,
            'hypertensive': hypertensive_encoded,
            'family_hypertension': family_hypertension_encoded,
            'cardiovascular_disease': cardiovascular_encoded,
            'stroke': stroke_encoded,
            'gender_encoded': gender_encoded
        }
        
        # Affichage des données saisies
        with st.expander("📋 Données saisies"):
            col1, col2, col3 = st.columns(3)
            
            data_items = list(patient_data.items())
            items_per_col = len(data_items) // 3 + 1
            
            for i in range(3):
                with [col1, col2, col3][i]:
                    start_idx = i * items_per_col
                    end_idx = min((i + 1) * items_per_col, len(data_items))
                    
                    for key, value in data_items[start_idx:end_idx]:
                        if key != 'gender_encoded':
                            display_key = key.replace('_', ' ').title()
                            st.metric(display_key, value)
        
        # Simulation de prédiction (si modèle non chargé)
        if not model_loaded:
            st.warning("Mode démo - Prédiction simulée")
            
            # Simulation basée sur des règles simples
            risk_score = 0
            
            # Facteurs de risque
            if age >= 45:
                risk_score += 0.2
            if glucose >= 7.0:
                risk_score += 0.3
            if bmi >= 30:
                risk_score += 0.2
            if family_diabetes_encoded == 1:
                risk_score += 0.15
            if hypertensive_encoded == 1:
                risk_score += 0.1
            if systolic_bp >= 140 or diastolic_bp >= 90:
                risk_score += 0.05
            
            # Normalisation du score
            probability = min(risk_score, 0.95)
            prediction = 1 if probability >= prediction_threshold else 0
            
        else:
            # Utilisation du modèle réel
            try:
                # Création du DataFrame
                patient_df = pd.DataFrame([patient_data])
                
                # Vérification des features
                missing_features = set(features) - set(patient_df.columns)
                if missing_features:
                    st.error(f"Features manquantes: {missing_features}")
                    st.stop()
                
                # Sélection des features
                patient_df = patient_df[features]
                
                # Normalisation
                patient_scaled = scaler.transform(patient_df)
                
                # Prédiction
                probability = model.predict_proba(patient_scaled)[0, 1]
                prediction = 1 if probability >= prediction_threshold else 0
                
            except Exception as e:
                st.error(f"Erreur lors de la prédiction: {e}")
                st.stop()
        
        # Affichage des résultats
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Jauge de risque
            fig, ax = plt.subplots(figsize=(6, 1))
            ax.barh([0], [probability], color='lightgray', height=0.3)
            ax.barh([0], [probability], color='red' if probability >= 0.7 else 
                   'orange' if probability >= 0.3 else 'green', height=0.3)
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.3, 0.7, 1])
            ax.set_xticklabels(['0', 'Faible', 'Modéré', 'Élevé'])
            ax.set_yticks([])
            ax.set_title(f"Risque de diabète: {probability:.1%}")
            st.pyplot(fig)
        
        with col2:
            # Résultat de prédiction
            if prediction == 1:
                st.error("### ⚠️ Risque de diabète DÉTECTÉ")
                st.metric("Probabilité", f"{probability:.1%}")
                st.metric("Statut", "Diabétique")
            else:
                st.success("### ✅ Risque de diabète FAIBLE")
                st.metric("Probabilité", f"{probability:.1%}")
                st.metric("Statut", "Non-diabétique")
        
        with col3:
            # Seuil de décision
            st.info(f"### ⚙️ Seuil utilisé: {prediction_threshold}")
            st.metric(
                "Décision",
                "Diabétique" if probability >= prediction_threshold else "Non-diabétique"
            )
            st.caption(f"Probabilité: {probability:.3f} | Seuil: {prediction_threshold}")
        
        # Interprétation détaillée
        st.markdown("---")
        st.subheader("📋 Interprétation et recommandations")
        
        if probability < 0.3:
            st.success("""
            ## 🟢 RISQUE FAIBLE
            
            ### Points positifs:
            - Facteurs de risque bien contrôlés
            - Profil métabolique favorable
            - Mode de vie probablement sain
            
            ### Recommandations:
            - Continuer les bonnes habitudes
            - Contrôle annuel des indicateurs
            - Maintenir un poids santé
            - Activité physique régulière
            """)
            
        elif probability < 0.7:
            st.warning("""
            ## 🟡 RISQUE MODÉRÉ
            
            ### Facteurs de risque identifiés:
            - Un ou plusieurs indicateurs dans la zone d'attention
            - Pré-diabète possible
            - Nécessite une surveillance
            
            ### Recommandations:
            - Consultation médicale recommandée
            - Test de glycémie à jeun
            - Modification du mode de vie
            - Suivi trimestriel
            - Programme de prévention
            """)
            
        else:
            st.error("""
            ## 🔴 RISQUE ÉLEVÉ
            
            ### Urgence médicale:
            - Forte probabilité de diabète
            - Consultation IMMÉDIATE requise
            - Tests complémentaires nécessaires
            
            ### Actions immédiates:
            1. **Consultation médicale URGENTE**
            2. Tests sanguins complets
            3. Évaluation par un endocrinologue
            4. Plan de traitement personnalisé
            5. Surveillance étroite
            
            ### Facteurs contributifs identifiés:
            """)
            
            # Identification des facteurs à risque
            risk_factors = []
            if glucose >= 7.0:
                risk_factors.append(f"• Glycémie élevée ({glucose} mmol/L)")
            if bmi >= 30:
                risk_factors.append(f"• Obésité (IMC: {bmi:.1f})")
            if age >= 45:
                risk_factors.append(f"• Âge ({age} ans)")
            if family_diabetes_encoded == 1:
                risk_factors.append("• Antécédents familiaux de diabète")
            if hypertensive_encoded == 1:
                risk_factors.append("• Hypertension")
            
            for factor in risk_factors:
                st.write(factor)
        
        

