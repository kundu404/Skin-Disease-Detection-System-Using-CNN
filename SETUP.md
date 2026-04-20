# Skin Disease Detection System - Setup & Usage

## 1. Install Requirements
```
pip install -r requirements.txt
```

## 2. Initialize the Database
```
python init_db.py
```

## 3. Run the Application
```
python app.py
```

## 4. Register a User and Promote to Admin
- Register a new user via `/register`.
- Visit `/promote/<user_id>` (replace `<user_id>` with the registered user's ID) to make the user an admin.

## 5. Access
- User Dashboard: `/dashboard`
- Admin Dashboard: `/admin`

## Features
- User registration/login
- Upload image for skin disease detection
- View list of doctors
- Submit feedback
- Admin can manage doctors and users

---

**Note:** Ensure `CNN1_trained_model.keras` and `class_names.json` are present in the main directory.
