git init
git add .
git commit -m "first commit"
git branch -M main
if (git remote | Select-String "origin") {
    git remote remove origin
}
git remote add origin https://github.com/Vijayinfant/dis.git
git push -u origin main
