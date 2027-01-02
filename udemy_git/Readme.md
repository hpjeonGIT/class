# Contents

# Title: The Git & Github Bootcamp
- Instructor: Colt Steele

# Title: Git: Become an Expert in Git & GitHub in 4 Hours
- Instructor: VideoLab by Jad Khalili

# Title: Git & GitHub Crash Course: Create a Repository From Scratch!
- Instructor: Kalob Taulien

------------------------------------------------------------

# Title: The Git & Github Bootcamp
- Instructor: Colt Steele

## Section 1: Course Orientation

### 1. Welcome To The Course!

### 2. Join Our Community!

### 3. What The Course Covers

### 4. A Note On The Exercises

### 5. Accessing The Slides & Diagrams

### 6. IMPORTANT NOTE: About The Slides Links

## Section 2: Introducing... Git!

### 7. What Really Matters In This Section

### 8. What Exactly Is Git?
- The world's most popular version control system
  - Tracks and manages changes to files over time

### 9. Visualizing Git
- How snapshot and branch work

### 10. A Quick History Of Git
- Linus Torvalds in 2005

### 11. Who Uses Git?
- Engineers & coders
- Tech-adjacent roles
- Governments
- Scientists: managing data sets
- Writers: writing with multiple authors

### 12. Git Vs. Github: What's The Difference?

## Section 3: Installation & Setup

### 13. What Really Matters In This Section

### 14. Installing Git: Terminal Vs. GUIs
- Git GUIs: SourceTree, GitKraken, GitUp, GitHub Desktop, ...

### 15. WINDOWS Git Installation

### 16. MAC Git Installation

### 17. Configuring Your Git Name & Email
```bash
$ git config --global user.name "HPJeon"
$ git config user.name
HPJeon
```
- Same for user.email

### 18. Installing GitKraken (Our GUI)
```bash
wget https://release.gitkraken.com/linux/gitkraken-amd64.deb
sudo apt install ./gitkraken-amd64.deb
```

### 19. Terminal Crash Course: Introduction

### 20. Terminal Crash Course: Navigation

### 21. Terminal Crash Course: Creating Files & Folders

### 22. Terminal Crash Course: Deleting Files & Folders

### 23. OPTIONAL: VS Code Color Theme

## Section 4: The Very Basics Of Git: Adding & Committing

### 24. What Really Matters In This Section

### 25. What Is A Git Repo?
- Repository
  - A workspace which tracks and manages files within a folder

### 26. Our First Commands: Git Init and Git Status
- mkdir MyFirstNovel
- cd MyFirstNovel
- git status # 
- git init

### 27. The Mysterious .Git Folder

### 28. A Common Early Git Mistake
- After you git init, do not run git init in the current folder or subfolder

### 29. The Committing Workflow Overview
- The basic git workflow
  - Work on stuff: make new files, edit files, delete files, etc
  - Add changes: group specific changes together
  - Commit: commit everything that was previously added

### 30. Staging Changes With Git Add
- git add: files to staging area
- git commit: move files to repo
```bash
$ vi outline.txt
$ vi character.txt
$ ls
character.txt  Intro  outline.txt
$ git status
On branch master

No commits yet

Untracked files:
  (use "git add <file>..." to include in what will be committed)
	character.txt
	outline.txt

nothing added to commit but untracked files present (use "git add" to track)
```
- No file has been added yet
```bash
$ git add character.txt outline.txt 
$ git status
On branch master

No commits yet

Changes to be committed:
  (use "git rm --cached <file>..." to unstage)
	new file:   character.txt
	new file:   outline.txt
```

### 31. Finally, The Git Commit Command!
- git commit command expects some message or description
```bash
$ git commit -m "Start work on outline and main characters"
[master (root-commit) 2ab8688] Start work on outline and main characters
 2 files changed, 5 insertions(+)
 create mode 100644 character.txt
 create mode 100644 outline.txt
$ git status
On branch master
nothing to commit, working tree clean
```

### 32. The Git Log Command (And More Committing)
```bash
$ vi chapter1.txt # create a new file
$ vi outline.txt # edit an existing file
$ git status
On branch master
Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
	modified:   outline.txt

Untracked files:
  (use "git add <file>..." to include in what will be committed)
	chapter1.txt

no changes added to commit (use "git add" and/or "git commit -a")
$ git add outline.txt chapter1.txt 
$ git status
On branch master
Changes to be committed:
  (use "git restore --staged <file>..." to unstage)
	new file:   chapter1.txt #<------- detect any new files
	modified:   outline.txt #<----- detects any change made

$ git commit -m "begin work on chapter 1"
[master e6c6eee] begin work on chapter 1
 2 files changed, 5 insertions(+), 1 deletion(-)
 create mode 100644 chapter1.txt
$ git status
On branch master
nothing to commit, working tree clean
$ git log
commit e6c6eeeb47d81512f4ac89763ffc87a145aa72f8 (HEAD -> master)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 19:08:19 2026 -0500

    begin work on chapter 1

commit 2ab8688c9094e28f2e8e7c776b20af07022ed0f4
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 19:01:35 2026 -0500

    Start work on outline and main characters
```
- `git add .` will stage all files in the current folder
- `git add ./Intro` will stage all files in the Intro folder

### 33. Committing Exercise
1. Create a new folder called `Shopping`
2. Initialize a new git repo inside of the `Shopping` folder (make sure you're not already inside of a Git repo!)
3. Make a new file called `yard.txt`
4. Make another new file called `groceries.txt`
5. Make a commit that includes both empty files.  The message should be "create yard and groceries lists"
6. In the `yard.txt` file, add the following changes:
    
    ```
    - 2 bags of potting soil
    - 1 bag of worm castings
    ```
    
7. In the `groceries.txt` file, add the following:
    
    ```
    - 4 tomatoes
    - 6 shallots
    - 1 fennel bulb
    ```
    
8. Make a new commit, including **ONLY the changes from the `groceries.txt` file.**  The commit message should be "add ingredients for tomato soup"
9. Make a second commit including **ONLY the changes to the `yard.txt` file.**  It should have the commit message "add items needed for garden box"
10. Next up, add the following line to the end of `groceries.txt`
    
    ```
    - couple of seed potatos
    ```
    
11. In the `yard.txt` file, change the first line so that it says "**3** bags of potting soil" instead of "2 bags of potting soil"
    
    ```
    - 3 bags of potting soil
    - 1 bag of worm castings
    ```
    
12. **Make a commit that includes the changes to BOTH files.**  The message should read "add items needed to grow potatoes"
13. **Use a Git command to display a list of the commits. You should see 4!**
```bash
$ mkdir Shopping
$ cd Shopping/
$ ls
$ git init
hint: Using 'master' as the name for the initial branch. This default branch name
hint: is subject to change. To configure the initial branch name to use in all
hint: of your new repositories, which will suppress this warning, call:
hint: 
hint: 	git config --global init.defaultBranch <name>
hint: 
hint: Names commonly chosen instead of 'master' are 'main', 'trunk' and
hint: 'development'. The just-created branch can be renamed via this command:
hint: 
hint: 	git branch -m <name>
Initialized empty Git repository in /home/.../Shopping/.git/
$ touch yard.txt
$ touch groceries.txt
$ git add .
$ git commit -m "create yard and groceries lists"
[master (root-commit) 0496b63] create yard and groceries lists
 2 files changed, 0 insertions(+), 0 deletions(-)
 create mode 100644 groceries.txt
 create mode 100644 yard.txt
$ git status
On branch master
nothing to commit, working tree clean
$ vi yard.txt
$ vi groceries.txt 
$ git add .
$ git status
On branch master
Changes to be committed:
  (use "git restore --staged <file>..." to unstage)
	modified:   groceries.txt
	modified:   yard.txt

$ git add groceries.txt
$ git status
On branch master
Changes to be committed:
  (use "git restore --staged <file>..." to unstage)
	modified:   groceries.txt
	modified:   yard.txt

$ git restore --staged yard.txt # removes the file from stage
$ git status
On branch master
Changes to be committed:
  (use "git restore --staged <file>..." to unstage)
	modified:   groceries.txt

Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
	modified:   yard.txt

$ git commit -m "add ingredients for tomator soup"
[master 4ae4d4c] add ingredients for tomator soup
 1 file changed, 3 insertions(+)
$ git add yard.txt 
$ git commit -m "add items needed for garden box"
[master 4a46c8b] add items needed for garden box
 1 file changed, 2 insertions(+)
$ vi groceries.txt 
$ vi yard.txt 
$ git add . 
$ git commit -m "add items needed to grow potatoes"
[master 489d1b6] add items needed to grow potatoes
 2 files changed, 3 insertions(+), 1 deletion(-)
$ git log
commit 489d1b6b0e67e335a481bc1920fca7b85355f481 (HEAD -> master)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 19:20:28 2026 -0500

    add items needed to grow potatoes

commit 4a46c8b276b6a167ce4d252d811cf69a7c8fc4cd
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 19:19:22 2026 -0500

    add items needed for garden box

commit 4ae4d4c1dd00316e16ff4134783d4ae0f3511634
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 19:19:06 2026 -0500

    add ingredients for tomator soup

commit 0496b63eaa18d68429b411d57ed2e5ae40774f54
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 19:17:17 2026 -0500

    create yard and groceries lists
```

## Section 5: Commits in Detail (And Related Topics)

### 34. What Really Matters In This Section

### 35. Navigating The Git Documentation
- https://git-scm.com
- https://git-scm.com/cheat-sheet

### 36. Keeping Your Commits Atomic
- Atomic commit: each commit focused on a single thing
- This makes it much easier to undo or rollback

### 37. Commit Messages: Present Or Past Tense?
- From the Git docs:
  - Describe your changes in imperative mood, as if you are giving orders to the codebase to change its behavior
  - Ex: [this patch] makes xxx do yyy -> make xxx do yyy

### 38. Escaping VIM & Configuring Git's Default Editor
- Invoking editor when `git commit` runs
  - No input from -m option
  - Enter message when an editor pops up
  - By default, nano editor will be used
- https://git-scm.com/book/en/v2/Appendix-C:-Git-Commands-Setup-and-Config  
  - vi: `git config --global core.editor "vi"`
  - vim: `git config --global core.editor "vim"`
  - vscode: `git config --global core.editor "code --wait"`
  - To confirm, `git var GIT_EDITOR`
### 39. A Closer Look At The Git Log Command
- https://git-scm.com/docs/git-log
- `--oneline` is a shorthand for `--pretty=oneline --abbrev-commit` used together

```bash
$ git log --oneline
c139664 (HEAD -> master) Reducing 2nd item
c3a03a6 Adding 3rd item
489d1b6 add items needed to grow potatoes
4a46c8b add items needed for garden box
4ae4d4c add ingredients for tomator soup
0496b63 create yard and groceries lists
```

### 40. Committing With A GUI
- sudo apt install git-gui
- git gui
- Repository -> Visualize master's History

<img src="./part40_gitgui.png" height="600">

### 41. Fixing Mistakes With Amend
- "Redo" the previous commit using --amend, instead of a completely new commit
- git commit -m "some commit"
- git add forgotten_file
- git commit --amend

### 42. Ignoring Files w/ .gitignore
- Some files/folders which must be skipped to committing
  - Secrets, API Keys, credentials, etc
  - OS files: .local/, .cache, Downloads/, *.so, build/, dist/, lib/, lib64/
  - Log files: *.log
  - Dependencies & packages: `__pycache__`, *.egg-info/
- .gitignore
  - .DS_Store
  - FolderName/ # slash must be included
  - `*.log` # any files with .log extension
```bash
$ cat .gitignore
*.jpg
TMP/
$ mkdir TMP
$ touch TMP/hello.txt
$ cp ~/Downloads/*.jpg .
$ ls
19969bbc217561152.jpg  TMP
19969c2b5e159df93.jpg  Vocaloid_Hatsune_Miku_cu_450756.jpg
19a05b19495581ec4.jpg  wallpapertip_hatsune-miku-wallpaper_15496.jpg
groceries.txt          yard.txt
thumb_crop_resize.jpg
$ vi yard.txt  # edit file
$ git status # *.jpg and TMP folder are not scanned
On branch master
Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
	modified:   yard.txt

Untracked files:
  (use "git add <file>..." to include in what will be committed)
	.gitignore

no changes added to commit (use "git add" and/or "git commit -a")
$ git add . # *.jpg and TMP folder are not staged
$ git status
On branch master
Changes to be committed:
  (use "git restore --staged <file>..." to unstage)
	new file:   .gitignore
	modified:   yard.txt

$ git commit -m "with .gitignore"
[master 60f2d2e] with .gitignore
 2 files changed, 3 insertions(+), 1 deletion(-)
 create mode 100644 .gitignore
$ git log --oneline
60f2d2e (HEAD -> master) with .gitignore
c139664 Reducing 2nd item
c3a03a6 Adding 3rd item
489d1b6 add items needed to grow potatoes
4a46c8b add items needed for garden box
4ae4d4c add ingredients for tomator soup
0496b63 create yard and groceries lists
```
- Sample .gitignore
  - For python: https://www.toptal.com/developers/gitignore/api/python

## Section 6: Working With Branches

### 43. What Really Matters In This Section
- What is HEAD?
- Branch?
- Switch?
- Checkout?

### 44. Introducing Branches
- Branches are alternative timelines for a project
- When we make changes on one branch, it doesn't affect other branches

### 45. The Master Branch (Or Is It Main?)
- The default branch name is "master"
- Not necessarily "master copy" but some projects may take it as "official branch"
- As of 2020, github renamed the default branch from master to main
  - Git uses master as default still

### 46. What On Earth Is HEAD?
- HEAD is a pointer that refers the current location in your repository
  - If the last commit was done to master branch, then the HEAD is master
- So far HEAD always points to the latest commit but we can move around

### 47. Viewing All Branches With Git Branch
- git branch # displays existing branches

### 48. Creating & Switching Branches
- git branch <branch_name>
  - Just create a new branch but not on it yet
- git switch <branch_name>  
  - Switch to the given branch
  - `git switch -`: switch to one past branch
```bash
$ mkdir RoadTripPlayList
$ cd RoadTripPlayList
$ git init
hint: Using 'master' as the name for the initial branch. This default branch name
hint: is subject to change. To configure the initial branch name to use in all
hint: of your new repositories, which will suppress this warning, call:
hint: 
hint: 	git config --global init.defaultBranch <name>
hint: 
hint: Names commonly chosen instead of 'master' are 'main', 'trunk' and
hint: 'development'. The just-created branch can be renamed via this command:
hint: 
hint: 	git branch -m <name>
Initialized empty Git repository in /home/hpjeon/hw/class/udemy_git/Branching/.git/
$ touch playlist.txt
$ vi playlist.txt 
$ git add .
$ git commit -m "My first commit"
[master (root-commit) 63dde3f] My first commit
 1 file changed, 2 insertions(+)
 create mode 100644 playlist.txt
$ git log
commit 63dde3f494374dabb3c518409f48ecda0d252d5b (HEAD -> master)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 20:55:49 2026 -0500

    My first commit
$ git branch
* master
$ git branch  oldies
$ git branch # still sits on master
* master
  oldies
$ git status
On branch master
nothing to commit, working tree clean
$ git log # we can find oldies, even though we're on master
commit 63dde3f494374dabb3c518409f48ecda0d252d5b (HEAD -> master, oldies)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 20:55:49 2026 -0500

    My first commit
$ git switch oldies
Switched to branch 'oldies'
$ git log # now on oldies
commit 63dde3f494374dabb3c518409f48ecda0d252d5b (HEAD -> oldies, master)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 20:55:49 2026 -0500

    My first commit
$ vi playlist.txt 
$ git add playlist.txt 
$ git commit -m "add carpenters"
[oldies 5988d9a] add carpenters
 1 file changed, 1 insertion(+)
$ git log
commit 5988d9a80358de0160d350b837068d9088fc0ffe (HEAD -> oldies)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 21:00:52 2026 -0500

    add carpenters

commit 63dde3f494374dabb3c518409f48ecda0d252d5b (master)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 20:55:49 2026 -0500

    My first commit
$ cat playlist.txt 
SOS - ABBA
One of us - ABBA
Top of the world - carpenters
$ git switch master
Switched to branch 'master'
$ cat playlist.txt  # the content is not updated as this is from master
SOS - ABBA
One of us - ABBA
```

### 49. More Practice With Branching
- `git branch <branch_name>` just creates, not switching
```bash
$ git branch noabba
$ git switch noabba
Switched to branch 'noabba'
$ git log
commit b41c94930cd3d31ed3de38cad9aa3bbc26428aed (HEAD -> noabba, oldies)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 21:07:47 2026 -0500

    adding one more carpenters

commit 5988d9a80358de0160d350b837068d9088fc0ffe (carpenters)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 21:00:52 2026 -0500

    add carpenters

commit 63dde3f494374dabb3c518409f48ecda0d252d5b (master)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 20:55:49 2026 -0500

    My first commit
$ vi playlist.txt 
$ git add .
$ git commit -m -a "removing abba"
error: pathspec 'removing abba' did not match any file(s) known to git
$ git commit -a -m  "removing abba"
[noabba a13a13d] removing abba
 1 file changed, 2 deletions(-)
$ git log
commit a13a13d756d7cfa61e6367372971b1aac1bef29c (HEAD -> noabba)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 21:10:53 2026 -0500

    removing abba

commit b41c94930cd3d31ed3de38cad9aa3bbc26428aed (oldies)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 21:07:47 2026 -0500

    adding one more carpenters

commit 5988d9a80358de0160d350b837068d9088fc0ffe (carpenters)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 21:00:52 2026 -0500

    add carpenters
```

### 50. Another Option: Git Checkout Vs. Git Switch
- git checkout <branch_name> == git switch <branch_name> + alpha
- Use switch instead of checkout for modern GIT
- git switch -c <branch_name> == git branch <branch_name> + git switch <branch_name>
  - Create a new branch then switch

### 51. Switching Branches With Unstaged Changes?
- After some modification, switching to other branch is not allowed
  - Commit or stashing is required

### 52. Deleting & Renaming Branches
- git branch -d <branch_name>
  - Depending on merging status, it may not work
- git branch -D <branch_name>
  - Delete brute-force
- In order to rename the existing branch:
  - git switch <branch_name>
  - git branch -m <new_name>

### 53. How Git Stores HEAD & Branches
```bash
$ cat .git/HEAD 
ref: refs/heads/master
$ tree .git/refs/
.git/refs/
├── heads
│   ├── carpenters
│   ├── master
│   ├── noabba
│   └── oldies
└── tags

3 directories, 4 files
$ cat .git/refs/heads/master  # it contains hash code from git log
63dde3f494374dabb3c518409f48ecda0d252d5b
$ git log
commit 63dde3f494374dabb3c518409f48ecda0d252d5b (HEAD -> master)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 20:55:49 2026 -0500

    My first commit
```

### 54. Branching Exercise
1. Make a new folder called `Patronus`
2. Make a new git repo inside the folder (make sure you're not in an existing repo)
3. Create a new file called `patronus.txt` (leave it empty for now)
4. Add and commit the empty file, with the message "add empty patronus file"
5. Immediately make a new branch called `harry` and another branch called `snape` (both based on the master branch)
6. Move to the `harry` branch using the "new" command to change branches.
7. In the `patronus.txt` file, add the following:
    
    ```
    HARRY'S PATRONUS
    
       /|       |\
    `__\\       //__'
       ||      ||
     \__`\     |'__/
       `_\\   //_'
       _.,:---;,._
       \_:     :_/
         |@. .@|
         |     |
         ,\.-./ \
         ;;`-'   `---__________-----.-.
        ;;;                         \_\
        ';;;                         |
          ;    |                      ;
          \   \     \        |      /
            \_, \    /        \     |\
              |';|  |,,,,,,,,/ \    \ \_
              |  |  |           \   /   |
              \  \  |           |  / \  |
              | || |           | |   | |
              | || |           | |   | |
              | || |           | |   | |
              |_||_|           |_|   |_|
              /_//_/           /_/   /_/
    ```

8. Add and commit the changes, with the commit message "add harry's stag patronus"
9. Move over to the `snape` branch using the "older" command to change branches.
10.  Put the following text in  the `patronus.txt` file:
    
    ```
    SNAPE'S PATRONUS
                       .     _,
                       |`\__/ /
                       \  . .(
                        | __T|
                        /   |
            _.---======='    |
          //               {}
          `|      ,   ,     {}
          \      /___;    ,'
            ) ,-;`    `\  //
          | / (        ;||
          ||`\\        |||
          ||  \\       |||
          )\   )\      )||
          `"   `"      `""
      ```

11. Add and commit the changes on the `snape` branch with the commit message "add snape's doe patronus"
12. Next, create a new branch based upon the `snape` branch called `lily`
13. Move to the `lily` branch
14. Edit the `patronus.txt` file so that it says `LILY'S PATRONUS` at the top instead of
`SNAPE'S PATRONUS` (leave the doe ascii-art alone)
15. Add and commit the change with the message "add lily's doe patronus"
16. Run a git command to list all branches (you should see 4)
17. **Bonus:** delete the `snape` branch (poor Snape)
```bash
$ mkdir Patronous
$ cd Patronous/
$ git init
hint: Using 'master' as the name for the initial branch. This default branch name
hint: is subject to change. To configure the initial branch name to use in all
hint: of your new repositories, which will suppress this warning, call:
hint: 
hint: 	git config --global init.defaultBranch <name>
hint: 
hint: Names commonly chosen instead of 'master' are 'main', 'trunk' and
hint: 'development'. The just-created branch can be renamed via this command:
hint: 
hint: 	git branch -m <name>
Initialized empty Git repository in /home/hpjeon/hw/class/udemy_git/Shopping/Patronous/.git/
$ touch patronous.txt
$ git add .
$ git commit -a -m "add empty patronous file"
[master (root-commit) 0c26233] add empty patronous file
 1 file changed, 0 insertions(+), 0 deletions(-)
 create mode 100644 patronous.txt
$ git branch "harry"
$ git branch "snape"
$ git switch "harry"
Switched to branch 'harry'
$ vi patronous.txt 
$ git add .
$ git commit -m "add harry's stag patronous"
[harry 4bb8dfd] add harry's stag patronous
 1 file changed, 26 insertions(+)
$ git checkout snape
Switched to branch 'snape'
$ git status
On branch snape
nothing to commit, working tree clean
$ vi patronous.txt 
$ git add .
$ git commit -m "add snape's doe patronous"
[snape fed5182] add snape's doe patronous
 1 file changed, 16 insertions(+)
$ git branch "lily" 
$ vi patronous.txt  # <- mistake! must switch to lily
$ git add .
$ git commit -m "add lily's doe patronous"
[snape f2dfdd8] add lily's doe patronous
 1 file changed, 1 insertion(+), 1 deletion(-)
$ git branch
  harry
  lily
  master
* snape
$ git switch lily
Switched to branch 'lily'
$ git branch -D snape
Deleted branch snape (was f2dfdd8).
$ git branch
  harry
* lily
  master
```

## Section 7: Merging Branches, Oh Boy!

### 55. What Really Matters In This Section

### 56. An Introduction To Merging
- We merge branches, not specific commits
- We always merge to the current HEAD branch
```bash
$ git switch master
$ git merge bugfix
```
  - Master catches up bugfix
  - Fast forward merge
```txt
BEFORE MERGE:
      A---B (master)
           \
            C---D (bugfix)

AFTER FAST-FORWARD MERGE:
      A---B---C---D (master, bugfix)
```

### 57. Performing A Fast Forward Merge
- Switch to master branch
- Then merge bugfix into master
```bash
$ git switch master
Switched to branch 'master'
$ git log
commit 63dde3f494374dabb3c518409f48ecda0d252d5b (HEAD -> master)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 20:55:49 2026 -0500

    My first commit
$ git merge oldies
Updating 63dde3f..b41c949
Fast-forward
 playlist.txt | 2 ++
 1 file changed, 2 insertions(+)
$ git log
commit b41c94930cd3d31ed3de38cad9aa3bbc26428aed (HEAD -> master, oldies)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 21:07:47 2026 -0500

    adding one more carpenters

commit 5988d9a80358de0160d350b837068d9088fc0ffe (carpenters)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 21:00:52 2026 -0500

    add carpenters

commit 63dde3f494374dabb3c518409f48ecda0d252d5b
Author: HP Jeon <bjeon11@gmail.com>
Date:   Wed Dec 30 20:55:49 2026 -0500

    My first commit
```
- After merge, git log of oldies is merged to master as well

### 58. Visualizing Merges

### 59. Generating Merge Commits
- Not all merges are fast forwards!
```txt
BEFORE MERGE:
      A---B----B2 (master)
           \
            C---D (bugfix)

AFTER MERGE COMMIT:
      A---B----B2 --- E (master, bugfix)
           \        /
            C------D (bugfix)
```
- Now B2 conflicts with D
- Merge commit is required
- Recursive merge: the classic default 3-way merge strategy used when two branches have diverged
  - Finds the merge base
  - Handles multiple ancestors recursively
  - Performs a 3 way merge
  - Creates a merge commit
  - Replaced by ort (Ostensibly Recursive's Twin) in git 2.50

### 60. Oh No! Merge Conflicts!
- Example:
```bash
$ git merge oldies
Auto-merging playlist.txt
CONFLICT (content): Merge conflict in playlist.txt
Automatic merge failed; fix conflicts and then commit the result.
```

### 61. Resolving Merge Conflicts
- The above step modifies playlist.txt as:
```txt
SOS - ABBA
One of us - ABBA
Top of the world - carpenters
Yesterday once more - carpenters
<<<<<<< HEAD
Added some gayo

=======
Added some Miku songs
>>>>>>> oldies
```
- Edit the file to resolve the conflict, and make sure remove all those "markers"
- Then add the changes and make a commit
  - git add playlist.txt
  - git commit -m "resolving conflict"
<img src="./part61_branch_merge.png" height="200">

### 62. Using VSCode To Resolve Conflicts

### 63. Merging Exercise
1. Fast forward merge
```bash
$ mkdir part1_ffmerge
$ cd part1_ffmerge
$ git init
hint: Using 'master' as the name for the initial branch. This default branch name
hint: is subject to change. To configure the initial branch name to use in all
hint: of your new repositories, which will suppress this warning, call:
hint: 
hint: 	git config --global init.defaultBranch <name>
hint: 
hint: Names commonly chosen instead of 'master' are 'main', 'trunk' and
hint: 'development'. The just-created branch can be renamed via this command:
hint: 
hint: 	git branch -m <name>
Initialized empty Git repository in /home/hpjeon/hw/class/udemy_git/Branching/part1_ffmerge/.git/
$ vi history.txt
$ git add .
$ git commit -m "first commit"
[master (root-commit) 958ae60] first commit
 1 file changed, 1 insertion(+)
 create mode 100644 history.txt
$ vi history.txt 
$ git commit -m "first commit"
On branch master
Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
	modified:   history.txt

no changes added to commit (use "git add" and/or "git commit -a")
$ git add .
$ git commit -m "second commit"
[master e5626c9] second commit
 1 file changed, 1 insertion(+)
$ git branch -c new01
$ git switch new01
Switched to branch 'new01'
$ vi history.txt 
$ git add .
$ git commit -m "commit from new01 branch"
[new01 6a68e8f] commit from new01 branch
 1 file changed, 1 insertion(+)
$ git branch master
fatal: a branch named 'master' already exists
$ git merge new01
Updating e5626c9..6a68e8f
Fast-forward
 history.txt | 1 +
 1 file changed, 1 insertion(+)
```
2. Merge commit (no conflicts)
```bash
$ mkdir part2_recmerge
$ cd part2_recmerge
$ git init
hint: Using 'master' as the name for the initial branch. This default branch name
hint: is subject to change. To configure the initial branch name to use in all
hint: of your new repositories, which will suppress this warning, call:
hint: 
hint: 	git config --global init.defaultBranch <name>
hint: 
hint: Names commonly chosen instead of 'master' are 'main', 'trunk' and
hint: 'development'. The just-created branch can be renamed via this command:
hint: 
hint: 	git branch -m <name>
Initialized empty Git repository in /home/hpjeon/hw/class/udemy_git/Branching/part2_recmerge/.git/
$ vi history.txt
$ git add .
$ git commit -m "first commit in master"
[master (root-commit) fb759ee] first commit in master
 1 file changed, 1 insertion(+)
 create mode 100644 history.txt
$ git branch new01
$ git switch new01
Switched to branch 'new01'
$ vi history.txt 
$ git add .
$ git commit -m "first commit from new01"
[new01 ee9d183] first commit from new01
 1 file changed, 1 insertion(+)
$ git log
commit ee9d183adc06e15c9cc1a77a20f4c7e74b415566 (HEAD -> new01)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Thu Dec 31 10:33:24 2026 -0500

    first commit from new01

commit fb759eeedbbb50bfb01fa94f14aba48b5ff79cbd (master)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Thu Dec 31 10:32:25 2026 -0500

    first commit in master
$ more history.txt 
step 1
step 2 from new01 branch
$ git switch master
Switched to branch 'master'
$ more history.txt 
step 1
$ vi patch.txt
$ git add patch.txt 
$ git commit -m "adding patch in the master"
[master 067a3b4] adding patch in the master
 1 file changed, 1 insertion(+)
 create mode 100644 patch.txt
$ ls
history.txt  patch.txt
$ git switch new01
Switched to branch 'new01'
$ ls
history.txt
$ git switch master
Switched to branch 'master'
$ git merge new01
Merge made by the 'ort' strategy.
 history.txt | 1 +
```
3. Conflicts!
```bash
$ mkdir part3_conflict
$ cd part3_conflict/
$ git init
hint: Using 'master' as the name for the initial branch. This default branch name
hint: is subject to change. To configure the initial branch name to use in all
hint: of your new repositories, which will suppress this warning, call:
hint: 
hint: 	git config --global init.defaultBranch <name>
hint: 
hint: Names commonly chosen instead of 'master' are 'main', 'trunk' and
hint: 'development'. The just-created branch can be renamed via this command:
hint: 
hint: 	git branch -m <name>
Initialized empty Git repository in /home/hpjeon/hw/class/udemy_git/Branching/part3_conflict/.git/
$ git add .
$ git commit -m "first commit in the master"
[master (root-commit) d46ebac] first commit in the master
 1 file changed, 1 insertion(+)
 create mode 100644 history.txt
$ git branch new01
$ git switch new01
Switched to branch 'new01'
$ vi history.txt 
$ git add .
$ git commit -m "commit from new01"
[new01 adba23f] commit from new01
 1 file changed, 1 insertion(+)
$ git switch master
Switched to branch 'master'
$ vi history.txt 
$ git add .
$ git commit -m "2nd commit from master"
[master b2492ec] 2nd commit from master
 1 file changed, 1 insertion(+)
$ git switch new01
Switched to branch 'new01'
$ vi history.txt 
$ git add .
$ git commit -m "2nd commit from new01"
[new01 9cddf09] 2nd commit from new01
 1 file changed, 1 insertion(+)
$ git switch master
Switched to branch 'master'
$ vi history.txt 
$ git add .
$ git commit -m "3rd commit from master"
[master 9dc4980] 3rd commit from master
 1 file changed, 1 insertion(+)
$ git merge new01
Auto-merging history.txt
CONFLICT (content): Merge conflict in history.txt
Automatic merge failed; fix conflicts and then commit the result.
$ cat history.txt 
1. created in master
<<<<<<< HEAD
2. 2nd edit from master
3. 3rd edit from master
=======
2. Edited from new01
3 2nd edit from new01
>>>>>>> new01
$ vi history.txt 
$ git add .
$ git commit -m "resolving conflict"
[master b4e8303] resolving conflict
$ git log
commit b4e8303460a3c2f761d47fe0c6308a445c8436c9 (HEAD -> master)
Merge: 9dc4980 9cddf09
Author: HP Jeon <bjeon11@gmail.com>
Date:   Thu Dec 31 10:41:48 2026 -0500

    resolving conflict

commit 9dc4980e30ac10785a2b6a169247ba70c1b87c4c
Author: HP Jeon <bjeon11@gmail.com>
Date:   Thu Dec 31 10:40:40 2026 -0500

    3rd commit from master

commit 9cddf09d5c5fa879bb75d54585be67f3ac5a110b (new01)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Thu Dec 31 10:40:09 2026 -0500

    2nd commit from new01

commit b2492ec576f77137ee42e079fbc4f959778a69de
Author: HP Jeon <bjeon11@gmail.com>
Date:   Thu Dec 31 10:39:40 2026 -0500

    2nd commit from master

commit adba23f9b4bf1a538f6c49b798b7a1f5007f3484
Author: HP Jeon <bjeon11@gmail.com>
Date:   Thu Dec 31 10:39:04 2026 -0500

    commit from new01

commit d46ebaced3f03d92d8f182bdde0469fe90a2dcc5
Author: HP Jeon <bjeon11@gmail.com>
Date:   Thu Dec 31 10:38:37 2026 -0500

    first commit in the master
```
- How to copy a local repo into another disk/folders?
```bash
$ mkdir part3_again
$ cd part3_again/
$ git clone ../../Branching/part3_conflict .
$ git log
commit b4e8303460a3c2f761d47fe0c6308a445c8436c9 (HEAD -> master, origin/master, origin/HEAD)
Merge: 9dc4980 9cddf09
Author: HP Jeon <bjeon11@gmail.com>
Date:   Thu Dec 31 10:41:48 2026 -0500

    resolving conflict

commit 9dc4980e30ac10785a2b6a169247ba70c1b87c4c
Author: HP Jeon <bjeon11@gmail.com>
Date:   Thu Dec 31 10:40:40 2026 -0500

    3rd commit from master

commit 9cddf09d5c5fa879bb75d54585be67f3ac5a110b (origin/new01)
Author: HP Jeon <bjeon11@gmail.com>
Date:   Thu Dec 31 10:40:09 2026 -0500

    2nd commit from new01

commit b2492ec576f77137ee42e079fbc4f959778a69de
Author: HP Jeon <bjeon11@gmail.com>
Date:   Thu Dec 31 10:39:40 2026 -0500

    2nd commit from master

commit adba23f9b4bf1a538f6c49b798b7a1f5007f3484
Author: HP Jeon <bjeon11@gmail.com>
Date:   Thu Dec 31 10:39:04 2026 -0500

    commit from new01

commit d46ebaced3f03d92d8f182bdde0469fe90a2dcc5
Author: HP Jeon <bjeon11@gmail.com>
Date:   Thu Dec 31 10:38:37 2026 -0500

    first commit in the master
```


## Section 8: Comparing Changes With Git Diff

### 64. What Really Matters In This Section
- How to use git diff

### 65. Introducing The Git Diff Command
- Git diff
  - Show changes b/w commits, branches, files, our working directory, and more!
  - Use along side git status and git log, providing better landscape
```bash  
$ git diff # nothing shown up as no modification is made
$ vi history.txt  # we do some change
$ git diff # now it shows the change
diff --git a/history.txt b/history.txt
index 48924d3..27b0004 100644
--- a/history.txt
+++ b/history.txt
@@ -3,3 +3,4 @@
 3. 2nd edit from master
 4. 2nd edit from new01
 5. 3rd edit from master
+6. Next step
```

### 66. A Guide To Reading Diffs
```bash
diff --git a/history.txt b/history.txt # a/File commited b/new File
index 48924d3..27b0004 100644 # hash of file a, b, internal meta data
--- a/history.txt # -/+ are used in @@ ... @@ below
+++ b/history.txt
@@ -3,3 +3,4 @@ # -3,3 means 3 lines from line 3 of a/history.txt. +3.4 means 4 lines from line 3 of b/history.txt
 3. 2nd edit from master
 4. 2nd edit from new01
 5. 3rd edit from master
+6. Next step  # this is from +++ b/history.txt
```
 
### 67. Viewing Unstaged Changes
- Basically git diff lists all the changes in the workding directory that are NOT staged for the next commit
```bash
$ git diff
diff --git a/history.txt b/history.txt
index 48924d3..27b0004 100644
--- a/history.txt
+++ b/history.txt
@@ -3,3 +3,4 @@
 3. 2nd edit from master
 4. 2nd edit from new01
 5. 3rd edit from master
+6. Next step
$ git add . # staging files
$ git diff # nothing shown up
$ 
```

### 68. Viewing Working Directory Changes
- git diff HEAD shows the change since the last commit regardless of staging or not
```bash
$ git add .
$ git diff # nothing shown as files are staged
$ git diff HEAD # still shows diff regardless of staging
diff --git a/history.txt b/history.txt
index 48924d3..27b0004 100644
--- a/history.txt
+++ b/history.txt
@@ -3,3 +3,4 @@
 3. 2nd edit from master
 4. 2nd edit from new01
 5. 3rd edit from master
+6. Next step
```

### 69. Viewing Staged Changes
- `git diff --staged` or `git diff --cached`
  - Lists the changes b/w the staging area and our last commit

### 70. Diffing Specific Files
- git diff history.txt

### 71. Comparing Changes Across Branches
- `git diff branchA..branchB` or `git diff branchA branchB`
```bash
$ git diff master..new01
diff --git a/history.txt b/history.txt
index 6a8e9e6..b0d09e6 100644
--- a/history.txt
+++ b/history.txt
@@ -1,7 +1,3 @@
 1. created in master
 2. Edited from new01
-4. 2nd edit from new01
-5. 3rd edit from master
-6. Next step
-7. After staging
-8. Another diff test
+3 2nd edit from new01
diff --git a/patch.txt b/patch.txt
deleted file mode 100644
index 802992c..0000000
--- a/patch.txt
+++ /dev/null
@@ -1 +0,0 @@
-Hello world
```

### 72. Comparing Changes Across Commits
- git diff commit1HASH..commit2HASH
```bash
$ git log --oneline # find hash code below
b554cca (HEAD -> master) adding patch
5f78a44 updating history
b4e8303 resolving conflict
9dc4980 3rd commit from master
9cddf09 (new01) 2nd commit from new01
b2492ec 2nd commit from master
adba23f commit from new01
d46ebac first commit in the master
$ git diff b554cca..b4e8303
diff --git a/history.txt b/history.txt
index 6a8e9e6..48924d3 100644
--- a/history.txt
+++ b/history.txt
@@ -1,7 +1,5 @@
 1. created in master
 2. Edited from new01
+3. 2nd edit from master
 4. 2nd edit from new01
 5. 3rd edit from master
-6. Next step
-7. After staging
-8. Another diff test
diff --git a/patch.txt b/patch.txt
deleted file mode 100644
index 802992c..0000000
--- a/patch.txt
+++ /dev/null
@@ -1 +0,0 @@
-Hello world
```

### 73. Visualizing Diffs With GUIs

### 74. Diff Exercise
-  Git Diff Exercise
This exercise comes with a starter repo that you will need to clone down to your machine.  We will be working with two bands: Queen and Fleetwood Mac and their various lineups over the years.

  - Part 1: Setup

Please run the following commands from your terminal.  Make sure you are not inside of a Git repo.

```
git clone https://github.com/Colt/git-diff-exercise
```

- Change into the newly created folder called `git-diff-exercise`.  You will be on a branch called `current` by default.
- Run `git switch 1970s`
- You should now have two branches that you can move between: `current` and `1970s` Each branch contains two files: `queen.txt` and `fleetwoodmac.txt`

  - Part 2: The Diffs

1. Compare the difference between the `1970s` branch and the `current` branch across all files
2. Compare the difference between the `1970s` branch and the `current` branch but only for the queen.txt file
3. Switch over to the `current` branch if you are not currently on it.   Run a diff to compare the current HEAD to the previous commit (you could use the commit hash or reference HEAD's parent commit)
4. While on the `current` branch, change the `queen.txt` file by replacing Adam Lambert with your own name.  Save the change.  Add `queen.txt` to the staging area.  DO NOT COMMIT YET!
5. Edit the `fleetwoodmac.txt` file, changing the lead singer from Stevie Nicks to Stevie Chicks (one of my chickens).  Save the file, but do not stage it.
6. Run a diff that would reveal the unstaged changes in the working directory (you should see only the change to `fleetwoodmac.txt` printed out)
7. Run a diff that would reveal only the staged changes (you should only see the change to `queen.txt` printed out)
8. Run a diff that prints all changes (staged and unstaged) since the prior commit (you should see both changes printed out)
```bash
$ git clone https://github.com/Colt/git-diff-exercise
Cloning into 'git-diff-exercise'...
remote: Enumerating objects: 15, done.
remote: Counting objects: 100% (15/15), done.
remote: Compressing objects: 100% (13/13), done.
remote: Total 15 (delta 1), reused 15 (delta 1), pack-reused 0 (from 0)
Receiving objects: 100% (15/15), done.
Resolving deltas: 100% (1/1), done.
$ ls
git-diff-exercise  part2_recmerge  RoadTripPlayList
part1_ffmerge      part3_conflict
$ cd git-diff-exercise/
$ ls
fleetwoodmac.txt  queen.txt
$ git branch
* current
$ git log
commit 09cbcc9df5625dabf78ecbc39f29b6984e7d70e1 (HEAD -> current, origin/current, origin/HEAD)
Author: Colt Steele <5498438+Colt@users.noreply.github.com>
Date:   Tue Feb 23 10:39:23 2021 -0800

    replace John Deacon as Queen's bassist

commit 15db96011ee62521736308b2ba5942a14486a347
Author: Colt Steele <5498438+Colt@users.noreply.github.com>
Date:   Tue Feb 23 10:34:59 2021 -0800

    add current queen lineup

commit 411c922d351287236d66f4a6c4826be756066420
Author: Colt Steele <5498438+Colt@users.noreply.github.com>
Date:   Tue Feb 23 10:33:55 2021 -0800

    add current fleetwood mac lineup

commit 247e20355404df30c851e4a4c504997c0d69aaf4 (origin/1970s)
Author: Colt Steele <5498438+Colt@users.noreply.github.com>
Date:   Tue Feb 23 10:32:37 2021 -0800

    add early 1970s fleetwood mac lineup

commit f31a79f458bdba73633b50119bed81ec89a346c8
Author: Colt Steele <5498438+Colt@users.noreply.github.com>
Date:   Tue Feb 23 10:31:56 2021 -0800

    add 1970 queen lineup
$ ls
fleetwoodmac.txt  queen.txt
$ ls
fleetwoodmac.txt  queen.txt
$ git switch 1970s
branch '1970s' set up to track 'origin/1970s'.
Switched to a new branch '1970s'
$ git branch
* 1970s
  current
$ git diff 1970s..current
diff --git a/fleetwoodmac.txt b/fleetwoodmac.txt
index 6f44367..653b184 100644
--- a/fleetwoodmac.txt
+++ b/fleetwoodmac.txt
@@ -1,5 +1,5 @@
-Lead Vocals: Jeremy Spencer
-Lead Guitar: Lindsey Buckingham
+Lead Vocals: Stevie Nicks
+Lead Guitar: Mike Campbell
 Bass: John McVie
 Drums: Mick Fleetwood
-Keyboard: None
\ No newline at end of file
+Keyboard: Christine McVie
\ No newline at end of file
diff --git a/queen.txt b/queen.txt
index 2ab2d04..0e0fa0d 100644
--- a/queen.txt
+++ b/queen.txt
@@ -1,4 +1,4 @@
-Lead Vocals: Freddie Mercury
+Lead Vocals: Adam Lambert
 Lead Guitar: Brian May
-Bass: Mike Grose
+Bass: Neil Fairclough
 Drums: Roger Taylor
\ No newline at end of file
$ git diff 1970s..current queen.txt
diff --git a/queen.txt b/queen.txt
index 2ab2d04..0e0fa0d 100644
--- a/queen.txt
+++ b/queen.txt
@@ -1,4 +1,4 @@
-Lead Vocals: Freddie Mercury
+Lead Vocals: Adam Lambert
 Lead Guitar: Brian May
-Bass: Mike Grose
+Bass: Neil Fairclough
 Drums: Roger Taylor
\ No newline at end of file
$ git switch current
Switched to branch 'current'
Your branch is up to date with 'origin/current'.
$ git diff HEAD
$ git log --oneline
09cbcc9 (HEAD -> current, origin/current, origin/HEAD) replace John Deacon as Queen's bassist
15db960 add current queen lineup
411c922 add current fleetwood mac lineup
247e203 (origin/1970s, 1970s) add early 1970s fleetwood mac lineup
f31a79f add 1970 queen lineup
$ git diff 09cbcc9 09cbcc9 15db960
$ git diff 09cbcc9 15db960
diff --git a/queen.txt b/queen.txt
index 0e0fa0d..f7f4a33 100644
--- a/queen.txt
+++ b/queen.txt
@@ -1,4 +1,4 @@
 Lead Vocals: Adam Lambert
 Lead Guitar: Brian May
-Bass: Neil Fairclough
+Bass: John Deacon
 Drums: Roger Taylor
\ No newline at end of file
$ vi queen.txt 
$ git add queen.txt  # staged
$ vi fleetwoodmac.txt # not staged
$ git diff  # staged file not shown
diff --git a/fleetwoodmac.txt b/fleetwoodmac.txt
index 653b184..9dae995 100644
--- a/fleetwoodmac.txt
+++ b/fleetwoodmac.txt
@@ -1,5 +1,5 @@
-Lead Vocals: Stevie Nicks
+Lead Vocals: Stevie Chicks
 Lead Guitar: Mike Campbell
 Bass: John McVie
 Drums: Mick Fleetwood
-Keyboard: Christine McVie
\ No newline at end of file
+Keyboard: Christine McVie
$ git diff HEAD # all files are shown (staged/unstaged)
diff --git a/fleetwoodmac.txt b/fleetwoodmac.txt
index 653b184..9dae995 100644
--- a/fleetwoodmac.txt
+++ b/fleetwoodmac.txt
@@ -1,5 +1,5 @@
-Lead Vocals: Stevie Nicks
+Lead Vocals: Stevie Chicks
 Lead Guitar: Mike Campbell
 Bass: John McVie
 Drums: Mick Fleetwood
-Keyboard: Christine McVie
\ No newline at end of file
+Keyboard: Christine McVie
diff --git a/queen.txt b/queen.txt
index 0e0fa0d..a32893b 100644
--- a/queen.txt
+++ b/queen.txt
@@ -1,4 +1,4 @@
-Lead Vocals: Adam Lambert
+Lead Vocals: John Doe 
 Lead Guitar: Brian May
 Bass: Neil Fairclough
-Drums: Roger Taylor
\ No newline at end of file
+Drums: Roger Taylor
```

## Section 9: The Ins and Outs of Stashing

### 75. What Really Matters In This Section

### 76. Why We Need Git Stash
1. My changes come with me to the destination branch: Those changes follow you until they are staged, if they don't conflict
```bash
$ git switch new01
Switched to branch 'new01'
$ vi history.txt 
$ git switch master
M	history.txt # this means that history.txt is Modified
Switched to branch 'master'
$ git switch new01
M	history.txt
Switched to branch 'new01'
```
2. Git won't let me switch if it detects potential conflicts
```bash
$ git branch
  master
* new01
$ vi history.txt # changed made in new01
$ git add .
$ git commit -m "second commit from new01"
[new01 ac50f63] second commit from new01
 1 file changed, 1 insertion(+)
$ git switch master
Switched to branch 'master'
$ vi history.txt # do some changes so it can conflict with new01 branch
$ git switch new01
error: Your local changes to the following files would be overwritten by checkout:
	history.txt
Please commit your changes or stash them before you switch branches.
```

### 77. Stashing Basics: Git Stash Save & Pop
- Stash: move away out of sight or hide 
- Running git stash will take all uncommitted changes (staged and unstaged) and stash them, reverting the changes in your working copy
  - To hide or stash them: `git stash` or `git stash save`
  - To recover changes: `git stash pop`

### 78. Practicing With Git Stash
```bash
$ git switch new01
error: Your local changes to the following files would be overwritten by checkout:
	history.txt
Please commit your changes or stash them before you switch branches.
$ git stash # hide changes
Saved working directory and index state WIP on master: 26c2bc2 first commit
$ git switch new01 # now switch works OK
Switched to branch 'new01'
$ git switch master
Switched to branch 'master'
$ git diff # as stashed, no change is found
$ git stash pop # recover stashed changes
On branch master
Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
	modified:   history.txt

no changes added to commit (use "git add" and/or "git commit -a")
Dropped refs/stash@{0} (9c8bde086b30d82824904d65de0f1df6d15cd244)
$ git diff # now diff is captured
diff --git a/history.txt b/history.txt
index e4f5670..620e7b9 100644
--- a/history.txt
+++ b/history.txt
@@ -1 +1,2 @@
 step 1 from master
```

### 79. Git Stash Apply
- git stash apply
  - Restores previously saved (stashed) changes back into your working directory (or branches) without deleting the stash from your stash list
```bash
$ git stash # stashed from master branch
Saved working directory and index state WIP on master: 26c2bc2 first commit
$ git switch new01
Switched to branch 'new01'
$ git stash apply
Auto-merging history.txt
CONFLICT (content): Merge conflict in history.txt
On branch new01
Unmerged paths:
  (use "git restore --staged <file>..." to unstage)
  (use "git add <file>..." to mark resolution)
	both modified:   history.txt

no changes added to commit (use "git add" and/or "git commit -a")
$ git diff
diff --cc history.txt
index 083f6eb,620e7b9..0000000
--- a/history.txt
+++ b/history.txt
@@@ -1,3 -1,2 +1,7 @@@
  step 1 from master
++<<<<<<< Updated upstream
 +Step2 from new01
 +Step3 from new01
++=======
+ Step X from master
++>>>>>>> Stashed changes
$ git switch master
Switched to branch 'master'
$ more history.txt 
step 1 from master
$ git diff
$ git stash pop
On branch master
Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
	modified:   history.txt

no changes added to commit (use "git add" and/or "git commit -a")
Dropped refs/stash@{0} (6bc4bd99d5eba2f651559f96938d79e5ea3fd6b1)
$ git diff
diff --git a/history.txt b/history.txt
index e4f5670..620e7b9 100644
--- a/history.txt
+++ b/history.txt
@@ -1 +1,2 @@
 step 1 from master
+Step X from master
```

### 80. Working With Multiple Stashes
- git stash
- Do something
- git stash
- Do something
- ...
- Multiple stashing will save all those changes in order
- But may not be recommended
```bash
$ git stash list
stash@{0}: WIP on master: 26c2bc2 first commit
$ vi history.txt 
$ git stash # 2nd stashing
Saved working directory and index state WIP on master: 26c2bc2 first commit
$ git stash list
stash@{0}: WIP on master: 26c2bc2 first commit
stash@{1}: WIP on master: 26c2bc2 first commit
```

### 81. Dropping & Clearing The Stash
- `git stash drop stash@{#}`
- `git stash clear` # drops all stash list

### 82. Stashing Exercise
- Stashing Exercise
1. Initialize a new git repo in a folder
2. Create a file called `diary.txt`.  Inside the file, add the following:
    
    ```
    I love my boss
    ```
    
3. Add and commit the changes on the `master` branch
4. Create a new branch called `the-truth`.  Switch to it.
5. In the `diary.txt` file, erase the contents and instead replace it with:
    
    ```
    I HATE MY BOSS
    I HATE MY BOSS
    I HATE MY BOSS
    I HATE MY BOSS
    I HATE MY BOSS
    ```
    
6. Save the file
7. **OH NO!** Your boss is walking towards you! Quick, switch over to the `master` branch!
8. **WHATTT?** The `diary.txt` file still contains our confession?  **Quick, stash the changes before your boss sees!!**
9. Your `diary.txt` file should now only contain "I love my boss"
10. As your boss walks by, add more lies to the `diary.txt` file:
    
    ```
    I love my boss
    I love my boss
    I love my boss
    ```
    
11. Add and commit your changes on the `master` branch.
12. Now that your boss has left, it's safe to get back to the truth! Switch over to the `the-truth` branch.
13. Retrieve the earlier changes that you stashed (I HATE MY BOSS x 5)
14. Add and commit the changes on the `the-truth` branch
```bash
$ mkdir Diary
$ cd Diary/
$ git init
hint: Using 'master' as the name for the initial branch. This default branch name
hint: is subject to change. To configure the initial branch name to use in all
hint: of your new repositories, which will suppress this warning, call:
hint: 
hint: 	git config --global init.defaultBranch <name>
hint: 
hint: Names commonly chosen instead of 'master' are 'main', 'trunk' and
hint: 'development'. The just-created branch can be renamed via this command:
hint: 
hint: 	git branch -m <name>
Initialized empty Git repository in /.../Diary/.git/
$ vi diary.txt
$ git add .
$ git commit -m "my first commit"
[master (root-commit) 05edb8a] my first commit
 1 file changed, 1 insertion(+)
 create mode 100644 diary.txt
$ git branch "the-truth"
$ git switch the-truth
Switched to branch 'the-truth'
$ vi diary.txt 
$ git switch master
M	diary.txt
Switched to branch 'master'
$ vi diary.txt 
$ git stash
Saved working directory and index state WIP on master: 05edb8a my first commit
$ vi diary.txt 
$ git add .
$ git commit -m "2nd commit from master"
[master e839859] 2nd commit from master
 1 file changed, 3 insertions(+)
$ git branch the-truth
fatal: a branch named 'the-truth' already exists
$ git switch the-truth
Switched to branch 'the-truth'
$ git stash list
stash@{0}: WIP on master: 05edb8a my first commit
$ git stash pop
On branch the-truth
Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
	modified:   diary.txt

no changes added to commit (use "git add" and/or "git commit -a")
Dropped refs/stash@{0} (74d37615eb6f992ef970b45c1a578217be96fc6d)
$ vi diary.txt 
$ git add .
$ git commit -m "commit from the-truth"
[the-truth 6121b33] commit from the-truth
 1 file changed, 7 insertions(+), 1 deletion(-)
$ git diff
$ git switch master
Switched to branch 'master'
$ git diff
$ git diff master..the-truth
diff --git a/diary.txt b/diary.txt
index 85859ed..0b6de7d 100644
--- a/diary.txt
+++ b/diary.txt
@@ -1,4 +1,7 @@
-    I love my boss
-    I love my boss
-    I love my boss
+    I HATE MY BOSS
+    I HATE MY BOSS
+    I HATE MY BOSS
+    I HATE MY BOSS
+    I HATE MY BOSS
+ 
```

## Section 10: Undoing Changes & Time Traveling

### 83. What Really Matters In This Section
- git restore
- git reset
- git revert

### 84. Checking Out Old Commits
- git checkout -> git switch + git restore in modern GIT
- git checkout HASHCODE : move to detached HEAD state
  - This is equivalent to `git switch -d HASHCODE`
```bash
$ git log --oneline
b554cca (HEAD -> master) adding patch
5f78a44 updating history
b4e8303 resolving conflict
9dc4980 3rd commit from master
9cddf09 (new01) 2nd commit from new01
b2492ec 2nd commit from master
adba23f commit from new01
d46ebac first commit in the master
$ git status
On branch master
nothing to commit, working tree clean
$ git checkout  b4e8303
Note: switching to 'b4e8303'.

You are in 'detached HEAD' state. You can look around, make experimental
changes and commit them, and you can discard any commits you make in this
state without impacting any branches by switching back to a branch.
...
$ git log --oneline
b4e8303 (HEAD) resolving conflict
9dc4980 3rd commit from master
9cddf09 (new01) 2nd commit from new01
b2492ec 2nd commit from master
adba23f commit from new01
d46ebac first commit in the master
```
- HEAD mostly points a branch, not a commit
- git checkout HASHCODE makes HEAD point at that commit, rather than branch

### 85. Re-Attaching Our Detached HEAD!
- Continue from the above part:
```bash
$ git status
HEAD detached at b4e8303 # HEAD detached
nothing to commit, working tree clean
$ git switch master
Previous HEAD position was b4e8303 resolving conflict
Switched to branch 'master'
$ git status
On branch master
nothing to commit, working tree clean
```
- In the detached HEAD state, we can inspect past code, do some experiments, and rebuild at specific commit regardless of branches
  - Any uncommitted changes in a detached HEAD state will:
    - Migrate to the branch you switch if there are no conflict
    - Yield an error message when switch command is made. 
  - If changes are committed in a detached HEAD state and if you switch into a branch, an orphaned state will be made
    - Instead of committing + switching into an existing branch, create a new branch and then commit

### 86. Referencing Commits Relative to HEAD
- `git checkout HEAD~1` # One commit before HEAD
- `git checkout HEAD~2` # Two commits before HEAD

### 87. Discarding Changes With Git Checkout
- `git checkout HEAD <filenames>` # discard the current channges and rever the files to the last commit
- `git checkout -- <filenames>` # discard/revert

### 88. Un-Modifying With Git Restore
- Since Git 2.23 (2019), git restore is introduced
- `git restore <filenames>` # discard the current channges and rever the files to the last commit
```bash
$ git diff
diff --git a/history.txt b/history.txt
index 6a8e9e6..6bb25e1 100644
--- a/history.txt
+++ b/history.txt
@@ -5,3 +5,4 @@
 6. Next step
 7. After staging
 8. Another diff test
+9. End
diff --git a/patch.txt b/patch.txt
index 802992c..5575f87 100644
--- a/patch.txt
+++ b/patch.txt
@@ -1 +1,2 @@
 Hello world
+In your hand
$ git restore history.txt patch.txt 
$ git diff # no changes found
$
```
- `git restore --source HEAD~1 <filenames>` # Revert the files into one commit before HEAD
```bash
$ git restore --source HEAD~2 history.txt 
$ git diff
diff --git a/history.txt b/history.txt
index 6a8e9e6..48924d3 100644
--- a/history.txt
+++ b/history.txt
@@ -1,7 +1,5 @@
 1. created in master
 2. Edited from new01
+3. 2nd edit from master
 4. 2nd edit from new01
 5. 3rd edit from master
-6. Next step
-7. After staging
-8. Another diff test
$ git restore ./history.txt 
$ git diff
$ 
```

### 89. Un-Staging Changes With Git Restore
- Unstaging files after git add: `git restore --staged <filenames>`
```bash
$ vi patch.txt 
$ git add patch.txt 
$ git status
On branch master
Changes to be committed:
  (use "git restore --staged <file>..." to unstage)
	modified:   patch.txt

$ git restore ./patch.txt  # not working as it is staged
$ git status
On branch master
Changes to be committed:
  (use "git restore --staged <file>..." to unstage)
	modified:   patch.txt
$ git restore --staged ./patch.txt # removed from stage but the change is still alive
$ git status # shows that it detects the change in patch.txt
On branch master
Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
	modified:   patch.txt

no changes added to commit (use "git add" and/or "git commit -a")
$ git diff
diff --git a/patch.txt b/patch.txt
index 802992c..d6e8e20 100644
--- a/patch.txt
+++ b/patch.txt
@@ -1 +1,2 @@
 Hello world
+How are you
$ git restore ./patch.txt # revert the file
$ git diff  # now no change is found
$
```

### 90. Undoing Commits With Git Reset
- `git reset <commit-hash>`
  - Not reverting files but removing the commits after that commit-hash
  - Therefore, the current files may not match the commit-hash, which was committed in the past
  - git diff may yield some changes, and you must stage/commit them if necessary
- `git reset --hard <commit-hash>`
  - Remove commits after the commit-has and undo changes in the files

### 91. Reverting Commits With...Git Revert
- `git revert <commit-hash>`
  - Removes the change in commit-hash to the current directory, keeping old commits
  - git add/commit are expected after then
- git reset vs revert  
  - git reset actually moves the branch pointer backwards, eliminating commits
    - Removing recent commits and going back along the tree
  - git revert creates a brand new commit which reverses/undoes the changes from a commit
    - git add/commit must be done to reflect the change
    - Creating new commit and moving forward along the tree
  - When commits are already shared with others, use git revert
    - If not, use git reset

### 92. Undoing Changes Exercise
- Undoing Things Exercise
  - This exercise is based around the Beatles' song Yesterday, and the evolution of its lyrics over time. 
  - Clone the repo I've created for you, using the following command (make sure you're not already in a repo when you run it!)
  - git clone https://github.com/Colt/yesterday-exercise
​
  - Change into the newly created directory.  You should see a file called lyrics.txt
  - Take a look at the commit history.  You should see 8 commits on the master branch.
  - Go "back in time" by checking out the very first commit.  Remember, this puts you in detached HEAD.  Take a look at the lyrics.txt  file to verify things have changed.  Then, leave detached HEAD by returning to the master branch.
  - Go back to the commit where the original version of the lyrics was completed.  The commit has the message "finish original lyrics".  Create a new branch called scrambled-eggs based upon this commit.  
  - Go back to the master branch
  - Delete everything in the lyrics.txt file.  Save the file. 
  - Oh no, that was a mistake!  USING A GIT COMMAND, discard the changes you made to lyrics.txt since the last commit. We saw a couple of ways of achieving this.
  - Suddenly you get a creative itch! You want to write your own parody lyrics!  Replace the contents of lyrics.txt with the following lyrics (from this website)
```
404
Guess this ain't the page you're looking for
On this website there are thousands more
With no error 404

Suddenly
This is not the page you thought you'd see
But it's not an error 403
Yes, 404s come easily
```​
  - Add and commit the changes on the master branch
  - Add this to the bottom of the lyrics.txt file:
``` 
Why it has to show, I don't know
Or what it's for
You typed something wrong?
Here's no song - it's 404

404
Adding 1% to twenty score
(I put that line in 'cause it scans, no more)
"Goodbye" from error 404
​```
  - Add and commit the changes to the master branch
  - After more consideration, you realize that you actually don't want the previous two commits (the 404 parody lyrics) on the master branch.  You want to move them to a new branch!
  - Use a git command to "undo" the prior two commits on master.  Make sure you KEEP THE CHANGES IN YOUR WORKING DIRECTORY.  Just undo the two git commits.  Your lyrics.txt file should still contain the 404 lyrics.
  - Create a new branch called 404, switch to it, and add and commit the 404 lyrics in your working directory.
  - Switch back to master and make sure lyrics.txt contains the actual lyrics to Yesterday
```bash
$ git clone https://github.com/Colt/yesterday-exercise
Cloning into 'yesterday-exercise'...
remote: Enumerating objects: 24, done.
remote: Counting objects: 100% (24/24), done.
remote: Compressing objects: 100% (9/9), done.
remote: Total 24 (delta 7), reused 24 (delta 7), pack-reused 0 (from 0)
Receiving objects: 100% (24/24), done.
Resolving deltas: 100% (7/7), done.
$ cd yesterday-exercise/
$ ls
lyrics.txt
$ more lyrics.txt 
Yesterday
All my troubles seemed so far away
Now it looks as though they're here to stay
Oh, I believe in yesterday

Suddenly
I'm not half the man I used to be
There's a shadow hanging over me
Oh, yesterday came suddenly

Why she had to go
I don't know, she wouldn't say
I said something wrong
Now I long for yesterday

Yesterday
Love was such an easy game to play
Now I need a place to hide away
Oh, I believe in yesterday
$ git log --oneline
f199959 (HEAD -> master, origin/master, origin/HEAD) rework final verse
8e3111c rework chorus
b88b254 rework second verse
b593444 rework first verse
cdd927c finish original lyrics
9518e20 add original chorus
9858f43 add original second verse
485a339 add original first verse
$ git switch  -d cdd927c
HEAD is now at cdd927c finish original lyrics
$ git status
HEAD detached at cdd927c
nothing to commit, working tree clean
$ git branch scrambled-eggs
$ git status
HEAD detached at cdd927c
nothing to commit, working tree clean
$ git diff
$ git switch master
Previous HEAD position was cdd927c finish original lyrics
Switched to branch 'master'
Your branch is up to date with 'origin/master'.
$ git log --oneline
b5b6a72 (HEAD -> master) appending lyrics
d2a7d25 replacing with 404
f199959 (origin/master, origin/HEAD) rework final verse
8e3111c rework chorus
b88b254 rework second verse
b593444 rework first verse
cdd927c (scrambled-eggs) finish original lyrics
9518e20 add original chorus
9858f43 add original second verse
485a339 add original first verse
$ git reset f199959
Unstaged changes after reset:
M	lyrics.txt
$ git diff
diff --git a/lyrics.txt b/lyrics.txt
index 519d824..a79bf1a 100644
--- a/lyrics.txt
+++ b/lyrics.txt
@@ -1,19 +1,19 @@
-Yesterday
-All my troubles seemed so far away
-Now it looks as though they're here to stay
-Oh, I believe in yesterday
+404
+Guess this ain't the page you're looking for
+On this website there are thousands more
+With no error 404
 
 Suddenly
-I'm not half the man I used to be
-There's a shadow hanging over me
-Oh, yesterday came suddenly
+This is not the page you thought you'd see
+But it's not an error 403
+Yes, 404s come easily
 
-Why she had to go
-I don't know, she wouldn't say
-I said something wrong
-Now I long for yesterday
+Why it has to show, I don't know
+Or what it's for
+You typed something wrong?
+Here's no song - it's 404
 
-Yesterday
-Love was such an easy game to play
-Now I need a place to hide away
-Oh, I believe in yesterday
\ No newline at end of file
+404
+Adding 1% to twenty score
+(I put that line in 'cause it scans, no more)
+"Goodbye" from error 404
$ git log --oneline
f199959 (HEAD -> master, origin/master, origin/HEAD) rework final verse
8e3111c rework chorus
b88b254 rework second verse
b593444 rework first verse
cdd927c (scrambled-eggs) finish original lyrics
9518e20 add original chorus
9858f43 add original second verse
485a339 add original first verse
$ git switch -c 404
Switched to a new branch '404'
$ git status
On branch 404
Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
	modified:   lyrics.txt

no changes added to commit (use "git add" and/or "git commit -a")
$ git add ./lyrics.txt 
$ git commit -m "commit from 404"
[404 f1a4e75] commit from 404
 1 file changed, 15 insertions(+), 15 deletions(-)
$ more lyrics.txt 
404
Guess this ain't the page you're looking for
On this website there are thousands more
With no error 404

Suddenly
This is not the page you thought you'd see
But it's not an error 403
Yes, 404s come easily

Why it has to show, I don't know
Or what it's for
You typed something wrong?
Here's no song - it's 404

404
Adding 1% to twenty score
(I put that line in 'cause it scans, no more)
"Goodbye" from error 404
$ git diff
$ git switch master
Switched to branch 'master'
Your branch is up to date with 'origin/master'.
$ more lyrics.txt 
Yesterday
All my troubles seemed so far away
Now it looks as though they're here to stay
Oh, I believe in yesterday

Suddenly
I'm not half the man I used to be
There's a shadow hanging over me
Oh, yesterday came suddenly

Why she had to go
I don't know, she wouldn't say
I said something wrong
Now I long for yesterday

Yesterday
Love was such an easy game to play
Now I need a place to hide away
Oh, I believe in yesterday
$ 
```

## Section 11: Github: The Basics

### 93. What Really Matters In This Section
- Cloning
- SSH Keys
- Git push

### 94. What Does Github Do For Us?
- Github is a hosting platform serving git repositories

### 95. Why You Should Use Github!

### 96. Cloning Github Repos With Git Clone
- A local copy of an existing repository
- `git clone <url>`

### 97. Cloning Non-Github Repos
- `git clone <url>` still works OK

### 98. A Quick Note for Windows Users Before the Next Lecture

### 99. Github Setup: SSH Config
- How to generate public key:
  - ssh-keygen -t ed25519 -C "your_email@example.com"
- https://docs.github.com/en/authentication/connecting-to-github-with-ssh/adding-a-new-ssh-key-to-your-github-account
- Generate ssh key: `ssh-keygen -t ed25519 -C "bjeon11@gmail.com"`
- The inject the content of `cat ~/.ssh/id_ed25519.pub` into github -> Settings -> SSH and GPG keys -> SSH keys
- Testing ssh connection
```bash
$ ssh -T git@github.com
The authenticity of host 'github.com (140.82.114.4)' can't be established.
ED25519 key fingerprint is SHA256:+DXXX/XXX.
This key is not known by any other names.
Are you sure you want to continue connecting (yes/no/[fingerprint])? yes
Warning: Permanently added 'github.com' (ED25519) to the list of known hosts.
Hi hpjeonGIT! You've successfully authenticated, but GitHub does not provide shell access.
```

### 100. Creating Our First Github Repo!
- Create an empty git repo at github
  - Then we connect the existing local repo into this new repo at github as a remote
  - The name doesn't need to match the one you have at your local PC

### 101. A Crash Course on Git Remotes
- Viewing remotes
  - `git remote` 
  - `git remote -v`
  - Displays a list of remotes (remote repository)
```bash
$ cd git-diff-exercise/ # downloaded code from class materials
$ ls
fleetwoodmac.txt  queen.txt
$ git remote
origin
$ git remote -v
origin	https://github.com/Colt/git-diff-exercise (fetch)
origin	https://github.com/Colt/git-diff-exercise (push)
```
- Adding a new remote
  - `git remote add <name> <url>`
  - name: "origin" as default but anything can be used
    - `git remote rename old_name new_name`
```bash
$ git remote add origin git@github.com:hpjeonGIT/udemy_git.git # do not use https://
$ git branch -M main # rename master branch as main
$ git push -u origin main

Enumerating objects: 8, done.
Counting objects: 100% (8/8), done.
Delta compression using up to 8 threads
Compressing objects: 100% (5/5), done.
Writing objects: 100% (8/8), 754 bytes | 754.00 KiB/s, done.
Total 8 (delta 0), reused 0 (delta 0), pack-reused 0
To github.com:hpjeonGIT/udemy_git.git
 * [new branch]      main -> main
branch 'main' set up to track 'origin/main'.
$ git branch
* main # now master branch is renamed as main
```

### 102. Introducing Git Push
- `git push origin master`: push up the master branch to our origin remote
```bash
$ git branch empty
$ git switch empty
Switched to branch 'empty'
$ ls Intro/
$ rm *.txt
$ git diff
diff --git a/chapter1.txt b/chapter1.txt
deleted file mode 100644
index c3eb492..0000000
--- a/chapter1.txt
+++ /dev/null
@@ -1,3 +0,0 @@
-Chapter 1
-- Some gibberish
-- copy paste from refer
diff --git a/character.txt b/character.txt
deleted file mode 100644
$ ls
Intro
$ git add .
$ git commit -m "making empty branch"
[empty 4b1de61] making empty branch
 3 files changed, 9 deletions(-)
 delete mode 100644 chapter1.txt
 delete mode 100644 character.txt
 delete mode 100644 outline.txt
$ git push origin empty
Enumerating objects: 3, done.
Counting objects: 100% (3/3), done.
Delta compression using up to 8 threads
Compressing objects: 100% (1/1), done.
Writing objects: 100% (2/2), 201 bytes | 201.00 KiB/s, done.
Total 2 (delta 0), reused 0 (delta 0), pack-reused 0
remote: 
remote: Create a pull request for 'empty' on GitHub by visiting:
remote:      https://github.com/hpjeonGIT/udemy_git/pull/new/empty
remote: 
To github.com:hpjeonGIT/udemy_git.git
 * [new branch]      empty -> empty
```
- Now github shows "empty" branch

### 103. Touring A Github Repo

### 104. Practice With Git Push
- git push origin newbranch

### 105. A Closer Look At Git Push
- How push works
- `git push <remote> <local_branch>:<remote_branch>`
```bash
$ git branch aboutCat
$ git switch aboutCat
Switched to branch 'aboutCat'
$ vi character.txt 
$ git add .
$ git commit -m "adding cats"
[aboutCat 7376031] adding cats
 1 file changed, 3 insertions(+)
$ git log --oneline
7376031 (HEAD -> aboutCat) adding cats
e6c6eee (origin/main, main) begin work on chapter 1
2ab8688 Start work on outline and main characters
$ git push origin aboutCat:RemoteCat
Enumerating objects: 5, done.
Counting objects: 100% (5/5), done.
Delta compression using up to 8 threads
Compressing objects: 100% (3/3), done.
Writing objects: 100% (3/3), 306 bytes | 306.00 KiB/s, done.
Total 3 (delta 1), reused 0 (delta 0), pack-reused 0
remote: Resolving deltas: 100% (1/1), completed with 1 local object.
remote: 
remote: Create a pull request for 'RemoteCat' on GitHub by visiting:
remote:      https://github.com/hpjeonGIT/udemy_git/pull/new/RemoteCat
remote: 
To github.com:hpjeonGIT/udemy_git.git
 * [new branch]      aboutCat -> RemoteCat
```
- Now github shows RemoteCat branch, not aboutCat

### 106. What does "git push -u" mean?
- `git push -u origin master`
  - Set the upstream of the branch we're push
    - We set **master** as upstream
  - Later, just doing `git push` works as `git push origin master`
  - If I set `git push -u origin aboutCat`, `git push` will work as `git push origin aboutCat`
```bash  
## main is registered as upstream
$ git switch aboutCat
$ git push  # becase I am on aboutCat branch, git push fails
fatal: The current branch aboutCat has no upstream branch.
To push the current branch and set the remote as upstream, use

    git push --set-upstream origin aboutCat

To have this happen automatically for branches without a tracking
upstream, see 'push.autoSetupRemote' in 'git help config'.

$ git push -u origin aboutCat # now I update the upstream as aboutCat
Total 0 (delta 0), reused 0 (delta 0), pack-reused 0
remote: 
remote: Create a pull request for 'aboutCat' on GitHub by visiting:
remote:      https://github.com/hpjeonGIT/udemy_git/pull/new/aboutCat
remote: 
To github.com:hpjeonGIT/udemy_git.git
 * [new branch]      aboutCat -> aboutCat
branch 'aboutCat' set up to track 'origin/aboutCat'.
$ git push # git push works OK now as I am on aboutCat branch
Everything up-to-date
```

### 107. Another Github Workflow: Cloning First

### 108. Main & Master: Github Default Branches
- Pushing master branch into github still works
- In the github menu, when creating a new repo, if you opt-in "Add a README file", main branch will be the default
- Actually you can have main and master branches together
  - But not recommended

### 109. Github Basics Exercise
- Github Basics Exercise
1. Create a new repository locally on your machine.
2. Create a new Github repository. Name it whatever you want.
3. Connect your local repo to the Github repo.
4. Optional: rename the default branch from master to main.
5. Make a new file called `favorites.txt`  Leave it empty. Make your first commit on the `main` branch.
6. Push up your `main` branch to Github! Make sure you see your empty `favorites.txt` file on Github.
7. Next, create two branches: `foods` and `movies`
8. Switch to the `foods` branch.  Add three (or more) of your favorite foods to the `favorites.txt` file.  Add and commit your changes on the `foods` branch.
9. Switch to the `movies` branch and add three or more of your favorite movies to the `favorites.txt` file.  Add and commit your changes on the movies branch.
10. Push up your `foods` branch to Github. Make sure you see it on Github!
11. Push up your `movies` branch to Github.  Make sure you see it on Github!
12. Merge the `foods` branch into the `main` branch.  Then merge the `movies` branch into the `main` branch.  If necessary, resolve conflicts so that you end up with your favorite foods and favorite movies in the same `favorites.txt` file. 
13. Push up the latest work on your `main` branch to Github.
```bash
$ cd HW109/
$ git init
hint: Using 'master' as the name for the initial branch. This default branch name
hint: is subject to change. To configure the initial branch name to use in all
hint: of your new repositories, which will suppress this warning, call:
hint: 
hint: 	git config --global init.defaultBranch <name>
hint: 
hint: Names commonly chosen instead of 'master' are 'main', 'trunk' and
hint: 'development'. The just-created branch can be renamed via this command:
hint: 
hint: 	git branch -m <name>
Initialized empty Git repository in /.../HW109/.git/
$ git branch -M main
$ git branch
$ vi README.md
$ git add .
$ git commit -m "my first commit"
[main (root-commit) e1ce999] my first commit
 1 file changed, 1 insertion(+)
 create mode 100644 README.md
$ git branch
* main
$ touch favorites.txt
$ git add .
$ git commit -m "my second commit"
[main 2d46e6e] my second commit
 1 file changed, 0 insertions(+), 0 deletions(-)
 create mode 100644 favorites.txt
$ ls
favorites.txt  README.md
$ git remote add origin git@github.com:hpjeonGIT/udemy109.git
$ git push -u origin main
Enumerating objects: 6, done.
Counting objects: 100% (6/6), done.
Delta compression using up to 8 threads
Compressing objects: 100% (3/3), done.
Writing objects: 100% (6/6), 482 bytes | 482.00 KiB/s, done.
Total 6 (delta 0), reused 0 (delta 0), pack-reused 0
To github.com:hpjeonGIT/udemy109.git
 * [new branch]      main -> main
branch 'main' set up to track 'origin/main'.
$ git branch movies
$ git branch
  main
* movies
$ git branch foods
$ ls
favorites.txt  README.md
$ vi favorites.txt 
$ git add .
$ git commit -m "real food"
[movies 6ea088f] real food
 1 file changed, 3 insertions(+), 3 deletions(-)
$ git status
On branch movies
nothing to commit, working tree clean
$ vi favorites.txt 
$ git add .
$ git commit -m "fav mov"
[movies f36e278] fav mov
 1 file changed, 3 insertions(+), 3 deletions(-)
$ git switch foods
Switched to branch 'foods'
$ vi favorites.txt 
$ git status
On branch foods
Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
	modified:   favorites.txt

no changes added to commit (use "git add" and/or "git commit -a")
$ git add .
$ git commit -m "from foods"
[foods 58841a8] from foods
 1 file changed, 3 insertions(+), 3 deletions(-)
$ git status
On branch foods
nothing to commit, working tree clean
$ git push origin foods
Enumerating objects: 8, done.
Counting objects: 100% (8/8), done.
Delta compression using up to 8 threads
Compressing objects: 100% (4/4), done.
Writing objects: 100% (6/6), 574 bytes | 574.00 KiB/s, done.
Total 6 (delta 0), reused 0 (delta 0), pack-reused 0
remote: 
remote: Create a pull request for 'foods' on GitHub by visiting:
remote:      https://github.com/hpjeonGIT/udemy109/pull/new/foods
remote: 
To github.com:hpjeonGIT/udemy109.git
 * [new branch]      foods -> foods
$ git push origin movies
Enumerating objects: 8, done.
Counting objects: 100% (8/8), done.
Delta compression using up to 8 threads
Compressing objects: 100% (4/4), done.
Writing objects: 100% (6/6), 566 bytes | 566.00 KiB/s, done.
Total 6 (delta 0), reused 0 (delta 0), pack-reused 0
remote: 
remote: Create a pull request for 'movies' on GitHub by visiting:
remote:      https://github.com/hpjeonGIT/udemy109/pull/new/movies
remote: 
To github.com:hpjeonGIT/udemy109.git
 * [new branch]      movies -> movies
$ git branch main
fatal: a branch named 'main' already exists
$ git switch main
Switched to branch 'main'
Your branch is ahead of 'origin/main' by 1 commit.
  (use "git push" to publish your local commits)
$ git merge foods
Auto-merging favorites.txt
CONFLICT (content): Merge conflict in favorites.txt
Automatic merge failed; fix conflicts and then commit the result.
$ vi favorites.txt 
$ git add .
$ git commit -m "merge foods"
[main 3857341] merge foods
$ git merge movies
Auto-merging favorites.txt
CONFLICT (content): Merge conflict in favorites.txt
Automatic merge failed; fix conflicts and then commit the result.
$ vi favorites.txt 
$ git add .
$ git commit -m "merge all"
[main 6f55913] merge all
$ git push origin main
Enumerating objects: 15, done.
Counting objects: 100% (15/15), done.
Delta compression using up to 8 threads
Compressing objects: 100% (7/7), done.
Writing objects: 100% (9/9), 932 bytes | 932.00 KiB/s, done.
Total 9 (delta 0), reused 0 (delta 0), pack-reused 0
To github.com:hpjeonGIT/udemy109.git
   2d46e6e..6f55913  main -> main
$ 
```
- When you push from branches other than main/master (default), github will say "Compare & pull request"

<img src="./part109_pullrequest.png" height="200">

- You may leave it as it is or merge into main/master from github menu

## Section 12: Fetching & Pulling

### 110. What Really Matters In This Section
- Remote tracking branches
- git fetch
- git pull

### 111. Remote Tracking Branches: What Are They?
- In a cloned & local repo: master vs origin/master
  - origin/master: remote name = origin, branch name = master
  - upstream/RC101: remote name = upstream, branch name = RC101
- To view the remote branch of the local repo: `git branch -r`
```bash
$ git branch
* aboutCat
  empty
  main
  master
$ git branch -r
  origin/RemoteCat
  origin/aboutCat
  origin/empty
  origin/main
  origin/master
```

### 112. Checking Out Remote Tracking Branches
- As I keep updating my local branch, origin/master will be different from master at local
```
                    master
                      |
      A---B---C---D---E
              |
            origin/master
```
- origin/master doesn't move unless you update/clone again
- This difference is shown from `git status` command:
```bash
$ git switch main
Switched to branch 'main'
Your branch is up to date with 'origin/main'.
$ git status
On branch main
Your branch is up to date with 'origin/main'. # origin/main vs main match

nothing to commit, working tree clean
$ git switch aboutCat
Switched to branch 'aboutCat'
Your branch is ahead of 'origin/aboutCat' by 1 commit.
  (use "git push" to publish your local commits)
$ git status
On branch aboutCat
Your branch is ahead of 'origin/aboutCat' by 1 commit.  # 1 commit difference
  (use "git push" to publish your local commits)

nothing to commit, working tree clean
```
- If you want to inspect remote branch, use `git checkout origin/branchName` or `git switch -d origin/branchName` then you will be on a detached HEAD state:
```bash
$ git branch -r
  origin/RemoteCat
  origin/aboutCat
  origin/empty
  origin/main
  origin/master
$ git switch -d origin/RemoteCat
HEAD is now at 7376031 adding cats
$ git status
HEAD detached at origin/RemoteCat
nothing to commit, working tree clean
```

### 113. Working With Remote Branches
- When cloning, only the default branch (main or master) will be cloned
  - Remote branches are shown using `git branch -r` command
  - You can land on a detached HEAD state using `git switch -d origin/food`
  - If you run `git switch food` from main branch, git will create "food" branch using "origin/food", then you will land on food branch
```bash
$ git clone https://github.com/Colt/remote-branches-demo.git
Cloning into 'remote-branches-demo'...
remote: Enumerating objects: 57, done.
remote: Total 57 (delta 0), reused 0 (delta 0), pack-reused 57 (from 1)
Receiving objects: 100% (57/57), 15.17 KiB | 15.17 MiB/s, done.
Resolving deltas: 100% (9/9), done.
$ cd remote-branches-demo/
/remote-branches-demo$ ls
cactus.txt  rose.txt
/remote-branches-demo$ git branch # only the default branch
* main
/remote-branches-demo$ git branch -r
  origin/HEAD -> origin/main
  origin/fantasy
  origin/food
  origin/main
  origin/more-fantasy
  origin/morefood
  origin/movies
$ git status
On branch main
Your branch is up to date with 'origin/main'.

nothing to commit, working tree clean
$ ls
cactus.txt  rose.txt
$ git switch -d origin/food
HEAD is now at ae2d02f Create tea.txt
$ ls
apple.txt  banana.txt  coffee.txt  popsicle.txt  tea.txt
$ git switch -
Previous HEAD position was ae2d02f Create tea.txt
Switched to branch 'main'
Your branch is up to date with 'origin/main'.
$ git switch food # now food branch is created from origin/food
branch 'food' set up to track 'origin/food'.
Switched to a new branch 'food'
$ git status
On branch food
Your branch is up to date with 'origin/food'.

nothing to commit, working tree clean
$ git branch # find food branch now
* food
  main
```

### 114. Git Fetch: The Basics

<img src="./part114_flow.png" height="400">

- Fetching: download changes from a remote repo but not integrated - they stay in remote branch (origin/master), and not integrated into local repo YET
- `git fetch <remote> <branch>`
  - `git fetch origin master` will update origin/master, not local master branch
  - `git fetch origin` will download all branches

### 115. Demonstrating Git Fetch
```bash
$ git switch main
Switched to branch 'main'
Your branch is up to date with 'origin/main'.
$ git status
On branch main
Your branch is up to date with 'origin/main'. # matching now

nothing to commit, working tree clean
# do some commits from github menu
$ git fetch origin main
remote: Enumerating objects: 8, done.
remote: Counting objects: 100% (7/7), done.
remote: Compressing objects: 100% (4/4), done.
remote: Total 4 (delta 0), reused 0 (delta 0), pack-reused 0 (from 0)
Unpacking objects: 100% (4/4), 1.86 KiB | 1.86 MiB/s, done.
From github.com:hpjeonGIT/udemy_git
 * branch            main       -> FETCH_HEAD
   e6c6eee..2d840a6  main       -> origin/main
$ git status # now some commit differences are found
On branch main
Your branch is behind 'origin/main' by 3 commits, and can be fast-forwarded.
  (use "git pull" to update your local branch)

nothing to commit, working tree clean
```

### 116. Git Pull: The Basics
- git pull retrieves changes from a remote repo. Unlike fetch, pull actually updates our HEAD branch with whatever changes are retrieved from the remote
- git pull = git fetch + git merge
- `git pull <remote> <branch>`
  - Your current branch or HEAD branch MATTERS as it will be updated from pulling  
```bash
$ git status
On branch main
Your branch is behind 'origin/main' by 3 commits, and can be fast-forwarded.
  (use "git pull" to update your local branch)

nothing to commit, working tree clean
$ git pull origin main
From github.com:hpjeonGIT/udemy_git
 * branch            main       -> FETCH_HEAD
Updating e6c6eee..2d840a6
Fast-forward
 chapter1.txt  | 1 +
 character.txt | 3 +++
 2 files changed, 4 insertions(+)
$ git status
On branch main
Your branch is up to date with 'origin/main'.

nothing to commit, working tree clean
```

### 117. Git Pull & Merge Conflicts
- One of following settings is required beforehand
  - `git config pull.rebase false`  # merge
  - `git config pull.rebase true`   # rebase
  - `git config pull.ff only`       # fast-forward only
```bash
$ vi coffee.txt
$ git add coffee.txt 
$ git commit -m "local coffee"
[main 5fb6a6a] local coffee
 1 file changed, 1 insertion(+)
 create mode 100644 coffee.txt
# Not add coffee.txt from github menu to yield conflict
$ git pull origin main
remote: Enumerating objects: 4, done.
remote: Counting objects: 100% (4/4), done.
remote: Compressing objects: 100% (2/2), done.
remote: Total 3 (delta 1), reused 0 (delta 0), pack-reused 0 (from 0)
Unpacking objects: 100% (3/3), 916 bytes | 916.00 KiB/s, done.
From github.com:hpjeonGIT/udemy_git
 * branch            main       -> FETCH_HEAD
   e7e73e3..f34da7f  main       -> origin/main
hint: You have divergent branches and need to specify how to reconcile them.
hint: You can do so by running one of the following commands sometime before
hint: your next pull:
hint: 
hint:   git config pull.rebase false  # merge
hint:   git config pull.rebase true   # rebase
hint:   git config pull.ff only       # fast-forward only
hint: 
hint: You can replace "git config" with "git config --global" to set a default
hint: preference for all repositories. You can also pass --rebase, --no-rebase,
hint: or --ff-only on the command line to override the configured default per
hint: invocation.
fatal: Need to specify how to reconcile divergent branches.
$ ls
chapter1.txt  character.txt  coffee.txt  Intro  outline.txt
# 
$ git config pull.rebase false
$ git pull origin main
From github.com:hpjeonGIT/udemy_git
 * branch            main       -> FETCH_HEAD
Auto-merging coffee.txt
CONFLICT (add/add): Merge conflict in coffee.txt
Automatic merge failed; fix conflicts and then commit the result.
$ vi coffee.txt # resolve conflict manually
$ git add coffee.txt 
$ git commit -m "resolving conflict"
[main cd3834d] resolving conflict
$ git log --oneline
cd3834d (HEAD -> main) resolving conflict
5fb6a6a local coffee
f34da7f (origin/main) Create coffee.txt
e7e73e3 Update chapter1.txt
2d840a6 Update chapter1.txt
f249271 Merge pull request #1 from hpjeonGIT/master
7376031 (origin/master, origin/RemoteCat, master) adding cats
e6c6eee begin work on chapter 1
2ab8688 Start work on outline and main characters
$ git status
On branch main
Your branch is ahead of 'origin/main' by 2 commits. # local coffee + merging
  (use "git push" to publish your local commits)

nothing to commit, working tree clean
```

### 118. A Shorter Syntax For Git Pull?
- `git pull`: Download from origin and update all branches
- git fetch:
  - Gets changes from remote branches
  - Does not merge
  - Safe to do anytime
- git pull
  - Gets changes from remote branches and updates the current branch
  - Can result in merge conflict
  - Not recommended if you have uncommitted changes!!!

## Section 13: Github Grab Bag: Odds & Ends

### 119. What Really Matters In This Section
- Public vs private
- Adding collaborators
- README and markdown
- Github Gists
- Github Pages

### 120. Github Repo Visibility: Public Vs. Private
- If any public repo becomes private, the old link will yield 404 error

### 121. Adding Github Collaborators
- User A: Manage access -> send invitation
- User B: Accept invitation

### 122. Github Collaboration Demo

### 123. What are READMEs?
- What this project does
- How to run the poroject
- Why it's noteworthy
- Who maintains the project

### 124. A Markdown Crash Course

### 125. Adding a README To A Project

### 126. Creating Github Gists
- gist: main point, core meaning
- A simple way to share code snippets and useful fragments with others, not entire stack
- github login -> gist.github.com -> create a gist

### 127. Introducing Github Pages
- A public webpage that is hosted and published via github
- A static web page 
- No server-side code like Python, Ruby, Node
- Just html/css/js

- User site
  - One user site per github account
  - You may host a portfolio or some personal contents
  - https://username.github.io
- Project sites
  - Per each github repo
  - https://username.github.io/repo-name

### 128. Github Pages Demo
- On each repo at github, go to settings
  - Pages -> Deploy from a branch
  - One of the branches in your repo must have index.html

<img src="./part128_ghpage.png" height="400">


## Section 14: Git Collaboration Workflows

### 129. What Really Matters In This Section
- Feature branch workflow
- PR(Pull requests)
- Forking
- Fork-and-clone workflow

### 130. The Pitfalls Of A Centralized Workflow
- Centralized workflow
  - AKA everyone works on master/main
    - Or only a single branch
  - AKA the most basic workflow possible
  - Straightforward and work for tiny teams
  - Everyone clones the repo and pushes
  - Too much conflicts and merging issue
  - May push incomplete code

### 131. Centralized Workflow Demonstration

### 132. The All-Important Feature Branch Workflow
- Feature branch workflow
  - All new development must be done on separate branches
  - Treat master/main branch as the official project history
  - Master/main branch will not contain broken code
  - Multiple teammates can collaborate on a single feature and share code back and forth without polluting the master/main branch
  - At certain point, each feature branch must be merged into main/master

### 133. Feature Branch Workflow Demo

### 134. Merging Feature Branches

### 135. Introducing Pull Requests
- Pull requests
  - Not native to git itself. Only at github or bitbucket
  - Alerts team-members to new work that needs to be reviewed. It provides a mechanism to approve or reject the work on a given branch
- The workflow
  - Do some work locally on a feature branch
  - Push up the feature branch to github
  - Open a pull request using the feature branch just pushed up to github
  - Wait for PR to be approved and merged. **Start a discussion on the PR.** This part depends on the team structure
- In GitLab, Merge-Request, not Pull-Request
- When you push from a feature branch (other than main/master), github shows "Compare & pull request" button

<img src="./part109_pullrequest.png" height="200">

- Or select "Pull requests" from top menu


### 136. Making Our First Pull Request

<img src="./part136.png" height="400">

### 137. Merging Pull Requests With Conflicts
- When there are conflicts from PR, automatic merge will be disabled. Resolve manually

<img src="./part137.png" height="400">

- After resolving manually, commit a merge

<img src="./part137_old_pr.png" height="400">

- To read comments from closed PRs, use query of `is:pr state:closed`

### 138. Configuring Branch Protection Rules
- In each repo, Settings -> Branches -> Branch protection rules
  - Can enforce to require PR for merging
  - Can enforce review for merging

### 139. Introducing Forking
- Fork & clone workflow
  - Every developer has their own github repo
- Forking
  - Create personal copies of other people's repo
  - Not native to git
  - Implemented by github  

<img src="./part139_fork.png" height="200">

### 140. Forking Demonstration

### 141. The Fork & Clone Workflow

### 142. Fork & Clone Workflow Demonstration

## Section 15: Rebasing: The Scariest Git Command?

### 143. What Really Matters In This Section
### 144. Why is Rebasing Scary? Is it?
### 145. Comparing Merging & Rebasing
### 146. Rebase Demo Pt 1: Setup & Merging
### 147. Rebasing Demo Pt 2: Actually Rebasing
### 148. The Golden Rule: When NOT to Rebase
### 149. Handling Conflicts & Rebasing

## Section 16:

### 150. What Really Matters In This Section
### 151. Introducing Interactive Rebase
### 152. Rewording Commits With Interactive Rebase
### 153. Fixing Up & Squashing Commits With Interactive Rebase
### 154. Dropping Commits With Interactive Rebase

## Section 17:

### 155. What Really Matters In This Section
### 156. The Idea Behind Git Tags
### 157. A Side Note On Semantic Versioning
### 158. Viewing & Searching Tags
### 159. Comparing Tags With Git Diff
### 160. Creating Lightweight Tags
### 161. Creating Annotated Tags
### 162. Tagging Previous Commits
### 163. Replacing Tags With Force
### 164. Deleting Tags
### 165. IMPORTANT: Pushing Tags

## Section 18:

### 166. What Really Matters In This Section
### 167. Working With The Local Config File
### 168. Inside Git: The Refs Directory
### 169. Inside Git: The HEAD file
### 170. Inside Git: The Objects Directory
### 171. A Crash Course On Hashing Functions
### 172. Git As A Key-Value Datastore
### 173. Hashing With Git Hash-Object
### 174. Retrieving Data With Git Cat-File
### 175. Deep Dive Into Git Objects: Blobs
### 176. Deep Dive Into Git Objects: Trees
### 177. Deep Dive Into Git Objects: Commits

## Section 19:

### 178. What Really Matters In This Section
### 179. Introducing Reflogs
### 180. The Limitations of Reflogs
### 181. The Git Reflog Show Command
### 182. Passing Reflog References Around
### 183. Time-Based Reflog Qualifiers
### 184. Rescuing Lost Commits With Reflog
### 185. Undoing A Rebase w/ Reflog - It's A Miracle!

## Section 20:

### 186. What Matters In This Section
### 187. The Global Git Config File
### 188. Writing Our First Git Alias
### 189. Setting Aliases From The Command Line
### 190. Aliases With Arguments
### 191. Exploring Existing Useful Aliases Online


------------------------------------------------------------

# Title: Git: Become an Expert in Git & GitHub in 4 Hours
- Instructor: VideoLab by Jad Khalili

## Section 1: Introduction

### 1. Introduction to Course

### 2. What is Git?
- Source control
  - It is usually saved in a series of snapshots and branches, which you can move back and forth between
  - Allows you to distribute your file changes over time, preventing against data loss/damage by creating backup snaphosts, and managing complex project structures

### 3. Git vs Github

### 4. Installing Git

## Section 2: The Terminal

### 5. Update about Terminal Section

### 6. Section Introduction 

### 7. Introduction to Terminal

### 8. Moving b/w Directories

### 9. Working with Files & Directories

## Section 3: Git Basics

### 10. Section Introduction

### 11. Git Cheatsheet
- https://github.com/joshnh/Git-Commands

- Getting & Creating Projects

| Command | Description |
| ------- | ----------- |
| `git init` | Initialize a local Git repository |
| `git clone ssh://git@github.com/[username]/[repository-name].git` | Create a local copy of a remote repository |

- Basic Snapshotting

| Command | Description |
| ------- | ----------- |
| `git status` | Check status |
| `git add [file-name.txt]` | Add a file to the staging area |
| `git add -A` | Add all new and changed files to the staging area |
| `git commit -m "[commit message]"` | Commit changes |
| `git rm -r [file-name.txt]` | Remove a file (or folder) |

- Branching & Merging

| Command | Description |
| ------- | ----------- |
| `git branch` | List branches (the asterisk denotes the current branch) |
| `git branch -a` | List all branches (local and remote) |
| `git branch [branch name]` | Create a new branch |
| `git branch -d [branch name]` | Delete a branch |
| `git push origin --delete [branch name]` | Delete a remote branch |
| `git checkout -b [branch name]` | Create a new branch and switch to it |
| `git checkout -b [branch name] origin/[branch name]` | Clone a remote branch and switch to it |
| `git branch -m [old branch name] [new branch name]` | Rename a local branch |
| `git checkout [branch name]` | Switch to a branch |
| `git checkout -` | Switch to the branch last checked out |
| `git checkout -- [file-name.txt]` | Discard changes to a file |
| `git merge [branch name]` | Merge a branch into the active branch |
| `git merge [source branch] [target branch]` | Merge a branch into a target branch |
| `git stash` | Stash changes in a dirty working directory |
| `git stash clear` | Remove all stashed entries |

- Sharing & Updating Projects

| Command | Description |
| ------- | ----------- |
| `git push origin [branch name]` | Push a branch to your remote repository |
| `git push -u origin [branch name]` | Push changes to remote repository (and remember the branch) |
| `git push` | Push changes to remote repository (remembered branch) |
| `git push origin --delete [branch name]` | Delete a remote branch |
| `git pull` | Update local repository to the newest commit |
| `git pull origin [branch name]` | Pull changes from remote repository |
| `git remote add origin ssh://git@github.com/[username]/[repository-name].git` | Add a remote repository |
| `git remote set-url origin ssh://git@github.com/[username]/[repository-name].git` | Set a repository's origin branch to SSH |

- Inspection & Comparison

| Command | Description |
| ------- | ----------- |
| `git log` | View changes |
| `git log --summary` | View changes (detailed) |
| `git log --oneline` | View changes (briefly) |
| `git diff [source branch] [target branch]` | Preview changes before merging |

### 12. The Git workflow
- Repositories
  - Called 'repos', store the full history and source control of a project
  - Locally or hosted on Github
  - Somewhere other than local location is called a 'remote repository'
- Commit: similar to taking a snapshot of the current state of the project, then storing it on a timeline

### 13. Creating a new Repository
- `git init` # initializes as a repo

### 14. Adding & Removing Files
- `git status` # info of stage
- `git add some_file`
- `git status` # shows that what changes have been made for next commit
- `git add .` # add all files in the current working folder
  - After deleting files manually, run `git add .` to update the status prior to commit
- `git rm --cached some_file` # removes the file from the stage, not physically deleting. The file will not be tracked anymore
  - `git rm -rf somefile` will remove the file from stage and the disk

### 15. Your First Commit
- Commit: makes a snapshot and put in the source track tree
- `git config --global user.email "you@example.com"`
- `git config --global user.name "your name"`
- `git commit -m "my commit message"`
- `git log` # shows all your commits
- `git push`

### 16. Git Checkout
- `git checkout hash_no_commit`: Go back to the commit stage
- `git checkout master`: come back to the latest commit
```bash
$ git init
$ touch  file01
$ git add file01
$ git commit -m "step01"
$ touch file2
$ git add .
$ git commit -m "step02"
$ touch file3
$ git add .
$ git commit -m "step03"
$ git log
commit d1f07fd163cfb4cdf006dbd449df683b09a00b56 (HEAD -> master)
Author: ...
Date:   Sat Dec 2 12:34:51 2023 -0500
    step03
commit 0f9f8d6720b604e9755596a75a6293d31eb49197
Author: ...
Date:   Sat Dec 2 12:34:42 2023 -0500
    step02
commit c5c3d3bb7ee9ac9594cf23df4d510a83b4e898ed
Author: ...
Date:   Sat Dec 2 12:34:25 2023 -0500
    step01
$ git checkout 0f9f8d6720b604e9755596a75a6293d31eb49197
$ git log
commit 0f9f8d6720b604e9755596a75a6293d31eb49197 (HEAD)
Author: hpjeonGIT <bjeon11@gmail.com>
Date:   Sat Dec 2 12:34:42 2023 -0500
    step02
commit c5c3d3bb7ee9ac9594cf23df4d510a83b4e898ed
Author: hpjeonGIT <bjeon11@gmail.com>
Date:   Sat Dec 2 12:34:25 2023 -0500
    step01
$ git checkout master
Previous HEAD position was 0f9f8d6 step02
Switched to branch 'master'
$ git log
commit d1f07fd163cfb4cdf006dbd449df683b09a00b56 (HEAD -> master)
Author: ...
Date:   Sat Dec 2 12:34:51 2023 -0500
    step03
commit 0f9f8d6720b604e9755596a75a6293d31eb49197
Author: ...
Date:   Sat Dec 2 12:34:42 2023 -0500
    step02
commit c5c3d3bb7ee9ac9594cf23df4d510a83b4e898ed
Author: ...
Date:   Sat Dec 2 12:34:25 2023 -0500
    step01
```

### 17. Git Revert & Reset
```bash
$ git revert 0f9f8d6720b604e9755596a75a6293d31eb49197 # will nano editor opens. ^x to save
$ git log
commit 035ce2cd13a9d414e3ae6a75e08ea7a0569b6400 (HEAD -> master)
Date:   Sat Dec 2 12:43:52 2023 -0500
    Revert "step02"
    This reverts commit 0f9f8d6720b604e9755596a75a6293d31eb49197.
commit d1f07fd163cfb4cdf006dbd449df683b09a00b56
Date:   Sat Dec 2 12:34:51 2023 -0500
    step03
commit 0f9f8d6720b604e9755596a75a6293d31eb49197
Date:   Sat Dec 2 12:34:42 2023 -0500
    step02
commit c5c3d3bb7ee9ac9594cf23df4d510a83b4e898ed
Date:   Sat Dec 2 12:34:25 2023 -0500
    step01
$ ls
file01  file3  #<--------- file2 is gone now
$ git revert 035ce2cd13a9d414e3ae6a75e08ea7a0569b6400 # revert of revert. ^x to save the nano editor
[master 098291d] Revert "Revert "step02""
 1 file changed, 0 insertions(+), 0 deletions(-)
 create mode 100644 file2
$ git log
commit 098291db1683bfbaa7cd55e65feeea9a37f0afa1 (HEAD -> master)
Date:   Sat Dec 2 12:44:28 2023 -0500
    Revert "Revert "step02""
    This reverts commit 035ce2cd13a9d414e3ae6a75e08ea7a0569b6400.
commit 035ce2cd13a9d414e3ae6a75e08ea7a0569b6400
Date:   Sat Dec 2 12:43:52 2023 -0500
    Revert "step02"
    This reverts commit 0f9f8d6720b604e9755596a75a6293d31eb49197.
commit d1f07fd163cfb4cdf006dbd449df683b09a00b56
Date:   Sat Dec 2 12:34:51 2023 -0500
    step03
commit 0f9f8d6720b604e9755596a75a6293d31eb49197
Date:   Sat Dec 2 12:34:42 2023 -0500
    step02
commit c5c3d3bb7ee9ac9594cf23df4d510a83b4e898ed
Date:   Sat Dec 2 12:34:25 2023 -0500
    step01
$ ls
file01  file2  file3  #<---------- now file2 is back
$ git log --oneline
098291d (HEAD -> master) Revert "Revert "step02""
035ce2c Revert "step02"
d1f07fd step03
0f9f8d6 step02
c5c3d3b step01
```
- Revert of revert will nullify the change

### 18. Types of Git Reset
- Soft: for minor mistakes - typo in the message
- Mixed: default - when some files are commited
- Hard: completely removes any change
```bash
$ git reset --soft d1f07fd #<--- step3
$ git log --oneline
d1f07fd (HEAD -> master) step03
0f9f8d6 step02
c5c3d3b step01
```

### 19. Creating a .gitignore
```bash
$ cat .gitignore
# images
*.webp
# sample log file
log.txt.txt
# for folders
tmp/*
$ ls
1.webp  file01  file3  log.txt.txt
$ git add .
$ git status
On branch master
Changes to be committed:
  (use "git restore --staged <file>..." to unstage)
	new file:   .gitignore
	new file:   file3
```
- Addressed files are not tracked

## Section 4: Git Branches

### 20. Section Introduction

### 21. What are Branches & why should you use them?
- Git branches are a way to create separate development paths without overriding or creating copies of your project
- Branches can be added, deleted, and merged, just like regular commits

### 22. Working with Branches

### 23. Editing Branches
- `git checkout -b dev` # make a new branch dev
- `git branch -a` # shows all branches
- `git checkout master`  # switches to master branch
- `git checkout dev`   # switches to dev branch
- `git branch -d dev` # removes dev branch

### 24. Merging Branches
- `git checkout dev`
- Do some works
- `git checkout master`
- `git merge dev`: merge dev branch into master

## Sectin 5: Github

### 25. Section Introduction

### 26. What is Github?

### 27. Creating a GitHub account

### 28. Creating our First Github Repository

### 29. Viewing Other Repositories

### 30. Download Github Repositories

## Section 6: Using Git Remotely

### 31. Section Introduction

### 32. Creating a new Remote Repository

### 33. The Push & Pull System

### 34. Pushing & Pulling to & from a Github Repository

### 35. Deleting Remote Branches
- git push origin --delete branch_name

## Section 7: Git GUI w/ SourceTree

### 36. Section Introduction

### 37. What is SourceTree?

### 38. Installing SourceTree

### 39. Settting up a new Repository

### 40. Introduciton to the SourceTree Environment

### 41. Stage & Commit

### 42. Interaction in SourceTree

### 43. Create and Remove Branches

### 44. Merge Branches

### 45. Push/Pull Requets

## Section 8: Goodbye

### 46. Goodbye

### 47. Continue your learning

## Section 9: Bonus Lectures

### 48. Note about Bonus Lectures

### 49. Git Rebase

------------------------------------------------------------

# Title: Git & GitHub Crash Course: Create a Repository From Scratch!
- Instructor: Kalob Taulien

## Section 1: Introduction

### 1. Introduction

### 2. Stream these videos in full HD!

### 3. Starting with Git and Github
- Cloning an existing repo to local machine
  - git clone https://github.com/XXX.git my_git_ex

### 4. Example Repo URL

### 5. A Quick Message

### 6. Adding Files and staging them
- git status: shows the status
- git add Readme.md: Staging. Not pushing yet
- git commit -m "my message here": committing
- git push origin master: Pushing or updating master repo
- git diff Readme.md: diffing

### 7. Committing your work and viewing differences
- git log: shows whave have been done

### 8. A super helpful git command!
- git log --topo-order --all --graph --date=local --pretty=format:'%C(green)%h%C(reset) %><(55,trunc)%s%C(red)%d%C(reset) %C(blue)[%an]%C(reset) %C(yellow)%ad%C(reset)%n'

### 9. Developer Support

### 10. Your Task

### 11. Where to Go next

### 12. Bonus material and where to go next

