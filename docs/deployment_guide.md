# Streamlit & GitHub Deployment Guide

This guide will walk you through uploading your project to GitHub manually and deploying it on Streamlit Community Cloud for free.

## Step 1: Prepare Your Project
1. **GitHub Check:** Ensure you have an empty remote repository `https://github.com/paarth-birla/NLP-Tasks` created on GitHub. Do not initialize it with a README or .gitignore on the web interface, as we are pushing an existing codebase.
2. **Review `.gitignore`:** The `.gitignore` file currently in the project root is properly configured to safely ignore your `venv/` (your local environment) and `results/` (your heavy `.pt` model weights) so they do not crash the Git upload.
3. **Review `requirements.txt`:** The `requirements.txt` is ready and contains everything Streamlit Cloud needs to run your app (PyTorch, Streamlit, and Datasets).

## Step 2: Upload to GitHub via Terminal
Open a **PowerShell** or Command Prompt window directly in your project directory (`c:\Users\HP\Desktop\Paarth Birla_MTech_AI&DS\NLP\Transformers`) and run these exact commands *one by one*:

```powershell
# 1. Initialize a fresh Git repository
git init

# 2. Add all your project files (the .gitignore will protect large files automatically)
git add .

# 3. Create a commit
git commit -m "Initial commit for NLP Transformer comparative study"

# 4. Rename the default branch to 'main'
git branch -M main

# 5. Link your local project to your GitHub repository
git remote add origin https://github.com/paarth-birla/NLP-Tasks.git

# 6. Push the code to GitHub (This will trigger the browser authentication automatically)
git push -u origin main
```

*(Note: If the final command triggers the "Git Credential Manager" pop-up or browser tab, complete the sign-in with your GitHub account.)*

## Step 3: Deploy on Streamlit Cloud
1. Open your browser and go to [share.streamlit.io](https://share.streamlit.io/).
2. Click **Continue with GitHub** to sign in.
3. Once logged in, click the **New app** button (top right).
4. If prompted, authorize Streamlit to access your GitHub repositories.
5. Fill out the deployment form exactly like this:
   - **Repository:** `paarth-birla/NLP-Tasks`
   - **Branch:** `main`
   - **Main file path:** `app.py`
6. Click **Deploy!**

## Step 4: View the App!
Streamlit will now start "baking" your app on a free remote server. You will see a terminal log on the screen as it reads your `requirements.txt` and installs PyTorch and the other dependencies. 

Within ~3-5 minutes, the environment will be ready, and your NLP Comparator app will be live on the internet!
