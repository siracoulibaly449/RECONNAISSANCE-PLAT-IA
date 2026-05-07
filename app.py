from flask import Flask, render_template, request
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import register_keras_serializable
import base64
from io import BytesIO
from PIL import Image




# 🔹 Initialiser Flask
app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# 🔹 Fix Dense
@register_keras_serializable()
class DenseIgnore(Dense):
    def __init__(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        super().__init__(*args, **kwargs)

# 🔹 Charger modèle
model = load_model(
    "model_cuisine.keras",
    custom_objects={"Dense": DenseIgnore}
)

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Modèle chargé avec succès !")

# 🔹 Classes
classes = ['apple_pie', 'baby_back_ribs', 'baklava', 'beef_carpaccio', 'beef_tartare', 'beet_salad', 'beignets', 
           'bibimbap', 'bread_pudding', 'breakfast_burrito', 'bruschetta', 'caesar_salad', 'cannoli', 'caprese_salad',
           'carrot_cake', 'ceviche', 'cheesecake', 'cheese_plate', 'chicken_curry', 'chicken_quesadilla', 
           'chicken_wings', 'chocolate_cake', 'chocolate_mousse', 'churros', 'clam_chowder', 'club_sandwich', 
           'crab_cakes', 'creme_brulee', 'croque_madame', 'cup_cakes', 'deviled_eggs', 'donuts', 'dumplings', 
           'edamame', 'eggs_benedict', 'escargots', 'falafel', 'filet_mignon', 'fish_and_chips', 'foie_gras', 
           'french_fries', 'french_onion_soup', 'french_toast', 'fried_calamari', 'fried_rice', 'frozen_yogurt', 
           'garlic_bread', 'gnocchi', 'greek_salad', 'grilled_cheese_sandwich', 'grilled_salmon', 'guacamole', 
           'gyoza', 'hamburger', 'hot_and_sour_soup', 'hot_dog', 'huevos_rancheros', 'hummus', 'ice_cream', 
           'lasagna', 'lobster_bisque', 'lobster_roll_sandwich', 'macaroni_and_cheese', 'macarons', 'miso_soup', 
           'mussels', 'nachos', 'omelette', 'onion_rings', 'oysters', 'pad_thai', 'paella', 'pancakes', 'panna_cotta', 
           'peking_duck', 'pho', 'pizza', 'pork_chop', 'poutine', 'prime_rib', 'pulled_pork_sandwich', 'ramen', 
           'ravioli', 'red_velvet_cake', 'risotto', 'samosa', 'sashimi', 'scallops', 'seaweed_salad', 
           'shrimp_and_grits', 'spaghetti_bolognese', 'spaghetti_carbonara', 'spring_rolls', 'steak', 
           'strawberry_shortcake', 'sushi', 'tacos', 'takoyaki', 'tiramisu', 'tuna_tartare', 'waffles']

# 🔹 Base d'ingrédients
INGREDIENTS_DB = {
    "apple_pie": ["Pâte", "Pommes", "Sucre", "Cannelle"],
    "baby_back_ribs": ["Côtes de porc", "Sauce barbecue", "Épices"],
    "baklava": ["Pâte filo", "Noix", "Miel", "Beurre"],
    "beef_carpaccio": ["Boeuf cru", "Huile d'olive", "Parmesan", "Roquette"],
    "beef_tartare": ["Boeuf cru", "Jaune d'œuf", "Cornichons", "Moutarde"],
    "beet_salad": ["Betterave", "Fromage de chèvre", "Noix", "Salade verte"],
    "beignets": ["Farine", "Œufs", "Lait", "Sucre"],
    "bibimbap": ["Riz", "Légumes", "Bœuf", "Œuf", "Sauce gochujang"],
    "bread_pudding": ["Pain", "Lait", "Œufs", "Sucre"],
    "breakfast_burrito": ["Tortilla", "Œufs", "Fromage", "Jambon", "Légumes"],
    "bruschetta": ["Pain", "Tomates", "Basilic", "Huile d'olive"],
    "caesar_salad": ["Salade romaine", "Parmesan", "Croûtons", "Poulet", "Sauce Caesar"],
    "cannoli": ["Pâte à cannoli", "Ricotta", "Sucre", "Chocolat"],
    "caprese_salad": ["Tomates", "Mozzarella", "Basilic", "Huile d'olive"],
    "carrot_cake": ["Carottes", "Farine", "Sucre", "Œufs", "Épices"],
    "ceviche": ["Poisson cru", "Citron", "Oignons", "Coriandre"],
    "cheesecake": ["Fromage frais", "Biscuits", "Beurre", "Sucre"],
    "cheese_plate": ["Assortiment de fromages", "Fruits", "Noix", "Pain"],
    "chicken_curry": ["Poulet", "Épices", "Lait de coco", "Oignons"],
    "chicken_quesadilla": ["Tortilla", "Poulet", "Fromage", "Légumes"],
    "chicken_wings": ["Ailes de poulet", "Sauce", "Épices"],
    "chocolate_cake": ["Farine", "Cacao", "Sucre", "Œufs", "Beurre"],
    "chocolate_mousse": ["Chocolat", "Œufs", "Crème", "Sucre"],
    "churros": ["Farine", "Œufs", "Sucre", "Huile"],
    "clam_chowder": ["Palourdes", "Pommes de terre", "Crème", "Oignons"],
    "club_sandwich": ["Pain", "Poulet", "Bacon", "Salade", "Tomate"],
    "crab_cakes": ["Crabe", "Chapelure", "Œuf", "Épices"],
    "creme_brulee": ["Crème", "Jaune d'œuf", "Sucre", "Vanille"],
    "croque_madame": ["Pain", "Jambon", "Fromage", "Œuf"],
    "cup_cakes": ["Farine", "Sucre", "Œufs", "Beurre", "Glaçage"],
    "deviled_eggs": ["Œufs", "Mayonnaise", "Moutarde", "Paprika"],
    "donuts": ["Farine", "Sucre", "Œufs", "Beurre", "Huile"],
    "dumplings": ["Farine", "Viande ou légumes", "Sauce soja"],
    "edamame": ["Fèves de soja", "Sel"],
    "eggs_benedict": ["Œufs", "Pain", "Jambon", "Sauce hollandaise"],
    "escargots": ["Escargots", "Beurre", "Ail", "Persil"],
    "falafel": ["Pois chiches", "Ail", "Persil", "Épices"],
    "filet_mignon": ["Bœuf", "Sel", "Poivre", "Beurre"],
    "fish_and_chips": ["Poisson", "Pommes de terre", "Huile", "Sel"],
    "foie_gras": ["Foie gras", "Sel", "Poivre", "Pain"],
    "french_fries": ["Pommes de terre", "Huile", "Sel"],
    "french_onion_soup": ["Oignons", "Bouillon", "Fromage", "Pain"],
    "french_toast": ["Pain", "Œufs", "Lait", "Sucre", "Cannelle"],
    "fried_calamari": ["Calamars", "Farine", "Huile", "Sel"],
    "fried_rice": ["Riz", "Œufs", "Légumes", "Sauce soja"],
    "frozen_yogurt": ["Yaourt", "Sucre", "Fruits"],
    "garlic_bread": ["Pain", "Beurre", "Ail", "Persil"],
    "gnocchi": ["Pommes de terre", "Farine", "Œufs", "Sauce"],
    "greek_salad": ["Tomates", "Concombre", "Olives", "Feta", "Oignon"],
    "grilled_cheese_sandwich": ["Pain", "Fromage", "Beurre"],
    "grilled_salmon": ["Saumon", "Citron", "Sel", "Poivre"],
    "guacamole": ["Avocat", "Oignon", "Citron", "Tomate", "Sel"],
    "gyoza": ["Pâte", "Viande", "Chou", "Sauce soja"],
    "hamburger": ["Pain", "Steak", "Fromage", "Salade", "Tomate"],
    "hot_and_sour_soup": ["Bouillon", "Tofu", "Champignons", "Vinaigre", "Épices"],
    "hot_dog": ["Pain", "Saucisse", "Ketchup", "Moutarde"],
    "huevos_rancheros": ["Œufs", "Tortilla", "Haricots", "Salsa"],
    "hummus": ["Pois chiches", "Tahini", "Ail", "Citron", "Huile d'olive"],
    "ice_cream": ["Lait", "Sucre", "Crème"],
    "lasagna": ["Pâtes", "Viande", "Fromage", "Sauce tomate"],
    "lobster_bisque": ["Homard", "Crème", "Bouillon", "Épices"],
    "lobster_roll_sandwich": ["Pain", "Homard", "Beurre", "Salade"],
    "macaroni_and_cheese": ["Macaronis", "Fromage", "Lait", "Beurre"],
    "macarons": ["Amandes", "Sucre", "Blancs d'œufs"],
    "miso_soup": ["Bouillon dashi", "Miso", "Tofu", "Algues"],
    "mussels": ["Moules", "Vin blanc", "Ail", "Beurre"],
    "nachos": ["Tortilla chips", "Fromage", "Salsa", "Guacamole"],
    "omelette": ["Œufs", "Lait", "Beurre", "Fromage"],
    "onion_rings": ["Oignons", "Farine", "Huile", "Sel"],
    "oysters": ["Huîtres", "Citron"],
    "pad_thai": ["Nouilles", "Crevettes", "Tofu", "Œufs", "Sauce tamarin"],
    "paella": ["Riz", "Safran", "Fruits de mer", "Poulet", "Légumes"],
    "pancakes": ["Farine", "Œufs", "Lait", "Sucre"],
    "panna_cotta": ["Crème", "Sucre", "Gélatine", "Vanille"],
    "peking_duck": ["Canard", "Crêpes", "Concombre", "Sauce hoisin"],
    "pho": ["Bouillon", "Nouilles", "Viande", "Herbes", "Épices"],
    "pizza": ["Pâte", "Sauce tomate", "Fromage", "Basilic"],
    "pork_chop": ["Côtelettes de porc", "Sel", "Poivre", "Herbes"],
    "poutine": ["Pommes de terre", "Fromage en grains", "Sauce brune"],
    "prime_rib": ["Bœuf", "Sel", "Poivre", "Ail"],
    "pulled_pork_sandwich": ["Pain", "Porc effiloché", "Coleslaw", "Sauce barbecue"],
    "ramen": ["Nouilles", "Bouillon", "Œuf", "Porc"],
    "ravioli": ["Pâtes", "Viande", "Fromage", "Sauce"],
    "red_velvet_cake": ["Farine", "Sucre", "Cacao", "Beurre", "Fromage frais"],
    "risotto": ["Riz", "Bouillon", "Fromage", "Beurre", "Oignons"],
    "samosa": ["Pâte", "Légumes", "Épices"],
    "sashimi": ["Poisson cru", "Citron", "Sauce soja"],
    "scallops": ["Saint-Jacques", "Beurre", "Ail", "Persil"],
    "seaweed_salad": ["Algues", "Vinaigre", "Sésame"],
    "shrimp_and_grits": ["Crevettes", "Grits", "Beurre", "Épices"],
    "spaghetti_bolognese": ["Pâtes", "Viande", "Sauce tomate", "Épices"],
    "spaghetti_carbonara": ["Pâtes", "Œufs", "Fromage", "Bacon", "Crème"],
    "spring_rolls": ["Pâte à rouleau", "Légumes", "Viande ou crevettes"],
    "steak": ["Viande", "Sel", "Poivre"],
    "strawberry_shortcake": ["Fraises", "Crème", "Biscuits"],
    "sushi": ["Riz", "Poisson", "Algues"],
    "tacos": ["Tortilla", "Viande", "Avocat", "Sauce"],
    "takoyaki": ["Pâte", "Poulpe", "Sauce", "Bonite"],
    "tiramisu": ["Mascarpone", "Œufs", "Sucre", "Café", "Biscuits"],
    "tuna_tartare": ["Thon cru", "Avocat", "Citron", "Sauce soja"],
    "waffles": ["Farine", "Œufs", "Lait", "Sucre"]
}
def get_recette(plat):
    recettes = {
        "pizza": {
            "ingredients": ["pâte", "tomate", "fromage"],
            "preparation": [
                "Étaler la pâte",
                "Ajouter la sauce tomate",
                "Mettre le fromage",
                "Cuire au four"
            ]
        },
        "hamburger": {
            "ingredients": ["pain", "steak", "salade", "fromage"],
            "preparation": [
                "Cuire le steak",
                "Assembler le burger",
                "Servir chaud"
            ]
        },
        "spaghetti_bolognese": {
            "ingredients": ["pâtes", "viande hachée", "tomate"],
            "preparation": [
                "Cuire les pâtes",
                "Préparer la sauce",
                "Mélanger et servir"
            ]
        }
    }

    # 🔹 Si le plat existe
    if plat in recettes:
        return recettes[plat]["ingredients"], recettes[plat]["preparation"]

    # 🔹 Sinon (important pour tes 100 classes)
    return ["Non disponible"], ["Recette non disponible pour ce plat"]

# 🔹 Route principale
def model_predict(img_array):
    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions[0])
    confidence = round(float(np.max(predictions[0])) * 100, 2)
    return classes[predicted_index], confidence

def get_ingredients(prediction):
    return INGREDIENTS_DB.get(prediction, ["Ingrédients non disponibles"])

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    ingredients = None
    preparation = None  # 🔹 Initialisation
    image_url = None
    confidence = None

    if request.method == 'POST':
        captured = request.form.get('captured_image')

        if captured and captured.startswith('data:image'):
            header, encoded = captured.split(",", 1)
            image_bytes = base64.b64decode(encoded)
            img = Image.open(BytesIO(image_bytes)).convert('RGB')

            filepath = os.path.join('static/uploads', 'webcam_capture.png')
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            img.save(filepath)
            image_url = '/' + filepath

            img = img.resize((224, 224))
            img_array = np.array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0

            prediction, confidence = model_predict(img_array)
            ingredients = get_ingredients(prediction)
            # 🔹 Toujours récupérer la préparation même pour webcam
            _, preparation = get_recette(prediction)

        elif 'file' in request.files and request.files['file'].filename != '':
            f = request.files['file']
            img = Image.open(f.stream).convert('RGB')
            filepath = os.path.join('static/uploads', f.filename)
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            img.save(filepath)
            image_url = '/' + filepath

            img = img.resize((224, 224))
            img_array = np.array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0

            prediction, confidence = model_predict(img_array)

            # 🔹 ingrédients + préparation
            ingredients = get_ingredients(prediction)
            _, preparation = get_recette(prediction)

    return render_template('index.html',
                       prediction=prediction,
                       ingredients=ingredients,
                       preparation=preparation,
                       image_url=image_url,
                       confidence=confidence)
# 🔥 Lancer serveur
if __name__ == '__main__':
    app.run(debug=True)