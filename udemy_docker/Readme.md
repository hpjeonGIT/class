# Docker and Kubernetes: The Complete Guide
- Instructor: Stephen Grider
- Update as of 2026. We remove deprecated elements

## Section 1: Dive Into Docker

### 1. Finished Code and Diagrams

### 2. Why Use Docker?
- Docker makes it really easy to install and run SW without worrying about setup or dependencies

### 3. What is Docker?
- Docker is a platform or ecosystem around creating and running containers
  - Docker client
  - Docker server
  - Docker machine
  - Docker images
  - Docker hub
  - Docker compose
- Image: single file with all the deps and config required to run a program  
- Container: instance of an image. Runs a program

### 4. Docker for Mac/Windows
- Docker client (docker CLI): tool that we issue commands to
- Docker Server (docker daemon): tool that is responsible for creating images, running containers, etc

### 5. Installing Docker on macOS

### 6. Installing Docker with WSL on Windows 10/11

### 7. Installing Docker on Linux
- As of 2026: sudo snap install docker

### 8. Using the Docker Client
```bash
$ docker version
Client:
 Version:           29.10.0
 API version:       1.57
 Go version:        go1.27.4
 Git commit:        fdd4b8e
 Built:             Tue Nov 17 16:49:50 2026
 OS/Arch:           linux/amd64
 Context:           default
permission denied while trying to connect to the docker API at unix:///var/run/docker.sock
$ sudo docker run hello-world
Unable to find image 'hello-world:latest' locally
latest: Pulling from library/hello-world
4f55086f7dd0: Pull complete 
d5e71e642bf5: Download complete 
Digest: sha256:1e4c05b897a751332ce85c7e9449da2d93514ea2dea6dbb0e2753c9e949b2bfa
Status: Downloaded newer image for hello-world:latest

Hello from Docker!
```
- You computer image cache for docker
  - For the cache location, check `docker info`
- When the requested image doesn't exist in the cache, it will contact docker-hub to download image

### 9. But Really...What's a Container?
- Namespacing: isolating resources per process (or group of processes)
- Cgroups: limit amount of resources used per process

### 10. How's Docker Running on Your Computer?

## Section 2: Manipulating Containers with the Docker Client

### 11. Docker run in detail
- docker run <image_name>
- How to run docker without sudo
```bash
$ sudo groupadd docker
$ sudo usermod -aG docker $USER
# logout/login again
$ newgrp docker # may need everytime on a new terminal?
$ docker run hello-world
# If permission denied
$ sudo chown root:docker /var/run/docker.sock
```

### 12. Overriding default commands
- docker run ImageName Overriding_command
```bash
$ docker run busybox ls
bin
dev
etc
home
lib
lib64
proc
root
sys
tmp
usr
var
```
  - Shows the files of the image busybox
- Overriding_command is from the container (image busybox). If the command doesn't exist in the container, the execution will fail
  - `docker run hello-world ls` fails as the image doesn't have the command

### 13. Listing running containers
- `docker ps`
  - Will show any running container
  - If the container is completed, no container will appear
- `docker ps --all`
  - All history of containers executed before

### 14. Container lifecycle
- docker run = docker pull + docker create + docker start
- docker pull: download a Docker image to cache
- docker create: file system snapshot and startup command are injected 
  - This command **DOES NOT CREATE** a new image to Docker Hub
  - It creates a new container using an existing image
  - To create a new image to docker hub, use `docker push` which will require docker login
- docker start: Runs a created container
- Demo:
```bash
$ docker create hello-world
6037ff00c07608ed46256af75719025f440ff03228d820b707f44b5c032745ab
$ docker start -a 6037ff00c07608ed46256af75719025f440ff03228d820b707f44b5c032745ab

Hello from Docker!

```
- `-a` attaches STDOUT/STDERR into the terminal
- "hello-world" is an image from docker hub
- The hash number is the identifier of the container just created
- `docker start` command runs the created container, not an image

### 15. Restarting stopped containers
```bash
$ docker run busybox echo hi there
hi there
$ docker ps --all
CONTAINER ID        IMAGE               COMMAND             CREATED             STATUS                     PORTS               NAMES
ac7c1b12ea53        busybox             "echo hi there"     11 seconds ago      Exited (0) 8 seconds ago                       sharp_driscoll
$ docker start ac7c1b12ea53
ac7c1b12ea53  <------------ id only
$ docker start -a ac7c1b12ea53
hi there <--------------- startup command or screen output with -a option
```
- Note that `docker run ac7c1b12ea53` will not work as it will try to create an image using the same hash number

### 16. Removing stopped containers
- docker system prune
  - Removes Stopped containers and all cached items

### 17. Retrieving log outputs
- docker logs <id>: Fetch the logs of a container
```bash
$ docker create busybox echo hi there
ecd50ddf8d2efea9be35b2d2762206b05cc6e3d3a9c384be1f78182ec464d211
$ docker start ecd50ddf8d2efea9be35b2d2762206b05cc6e3d3a9c384be1f78182ec464d211
ecd50ddf8d2efea9be35b2d2762206b05cc6e3d3a9c384be1f78182ec464d211
$ docker logs ecd50ddf8d2efea9be35b2d2762206b05cc6e3d3a9c384be1f78182ec464d211
hi there
```

### 18. Stopping containers
- `docker stop <id>`: sends SIGTERM. Does some cleaning and takes some time. After 10sec, SIGKILL is sent
- `docker kill <id>`: sends SIGKILL. Kills immediately
- SIGTERM vs SIGKILL
  - SIGTERM: shuts down a process gracefully so it can clean up
  - SIGKILL forces immediate termination with no cleanup

### 19. Multi-command containers

### 20. Executing commands in running containers
- Adding commands into the running containers
- docker exec -it id_container commands_new
- docker start vs docker exec
  - docker start boots up an existing or stopped container
  - docker exec runs a new command inside an already running container

### 21. The purpose of -it flag
- Combination of -i and -t
- -i: interactive
- -t: pretty print

### 22. Getting a command prompt in a container
- docker exec -it <id_container> sh
  - Let sh run interactively
  - Note that id_container is used, not id_image
```bash
# in the terminal 1
$ docker run busybox ping www.cnn.com
PING www.cnn.com (199.232.135.5): 56 data bytes
64 bytes from 199.232.135.5: seq=0 ttl=60 time=14.283 ms
64 bytes from 199.232.135.5: seq=1 ttl=60 time=14.093 ms
... # keep it running
# in the terminal 2
$ docker ps
CONTAINER ID   IMAGE     COMMAND              CREATED         STATUS         PORTS     NAMES
d78fe7b3252b   busybox   "ping www.cnn.com"   8 seconds ago   Up 7 seconds             vigilant_lewin
$ docker exec -it d78fe7b3252b sh
/ # ls
bin    dev    etc    home   lib    lib64  proc   root   sys    tmp    usr    var
```

### 23. Starting with a shell
- In the above method, we need two terminals, to ride on an running container
- We can have an interative shell on a container using an empty one
```bash
$ docker run -it busybox sh
/ # ls  # prompt pops up
bin    dev    etc    home   lib    lib64  proc   root   sys    tmp    usr    var
```

### 24. Container isolation
- Two containers generally don't share files each other

## Section 3: Building custom images through docker server

### 25. Creating Docker image
- Dockerfile: contains configuration file
- Specify a base image -> install additional apps -> specify a command to run on container startup

### 26. Buildkit for Docker Desktop
- Next-generation build engine for docker, replacing legacy builder
- Instead of one line at a time, it converts the build instructions into a Low-Level Build (LLB) dependency graph
- Key capabilities
  - Parallel execution
  - Smarter caching
  - Secure secret management
  - Efficient file transfers
  - Multi-architecture builds

### 27. Building a docker file
- Objective: create an image to run Redis
- `Dockerfile`: Capital D. No extension
```bash
# base image
FROM alpine
# Download and install a dependency
RUN apk add --update redis
# Tell the image what to do @start
CMD ["redis-server"]
```
- Command as of 2026:
  - Do not use `docker build .` Use an explicit image name using -t
```bash
$ docker build -t my-redis .
[+] Building 0.7s (7/7) FINISHED                                     docker:default
 => [internal] load build definition from Dockerfile                           0.0s
 => => transferring dockerfile: 233B                                           0.0s
 => [internal] load metadata for docker.io/library/ubuntu:24.04                0.5s
 => [auth] library/ubuntu:pull token for registry-1.docker.io                  0.0s
 => [internal] load .dockerignore                                              0.0s
 => => transferring context: 2B                                                0.0s
 => [1/2] FROM docker.io/library/ubuntu:24.04@sha256:168a88cc61bdd95c8f871e39  0.0s
 => => resolve docker.io/library/ubuntu:24.04@sha256:168a88cc61bdd95c8f871e39  0.0s
 => CACHED [2/2] RUN apt-get update && apt-get install -y --no-install-recomm  0.0s
 => exporting to image                                                         0.1s
 => => exporting layers                                                        0.0s
 => => exporting manifest sha256:2a4e81a0e5376bde51873b5b01600477e76b9829a57f  0.0s
 => => exporting config sha256:bac0a012d140ba6b9330d2ae9e957147ca63bb2a76a8d8  0.0s
 => => exporting attestation manifest sha256:a454124dcc807a4607b8769b5a2c9872  0.0s
 => => exporting manifest list sha256:c72f5cc5bae143a055c7fb0af0afc383111060d  0.0s
 => => naming to docker.io/library/my-redis:latest                             0.0s
 => => unpacking to docker.io/library/my-redis:latest                          0.0s
$ docker images
                                                                i Info →   U  In Use
IMAGE                ID             DISK USAGE   CONTENT SIZE   EXTRA
busybox:latest       a46257e06c82       6.81MB         2.23MB    U   
hello-world:latest   1e4c05b897a7       25.9kB         9.49kB    U   
my-redis:latest      c72f5cc5bae1        226MB         72.7MB        bash
```

### 28. Dockerfile Teardown

### 29. What's a base image?
- Installing Chrome on a computer with no OS

### 30. The build processs in detail
- Specify a base image: FROM alpine
- Run some commands to install additional programs: RUN apk add --update redis
- Specify a command to run on container startup: CMD["redis-server"]

### 31. A brief recap
- FROM: alphine => Alpine image
- RUN: apk add --update redis => The first temporary image with redis
- CMD: ["redis-server"] => Another temporary image with startup command
- This is for Alpine OS. For Ubuntu, use following Dockerfile:
```dockerfile
# base image
FROM ubuntu:24.04
# Download and install a dependency
RUN apt-get update && apt-get install -y --no-install-recommends redis
# Tell the image what to do @start
CMD ["redis-server"]
```
### 32. Rebuilds with cache
- When the base image/apps are in the cache, docker will recycle them, accelerating building images

### 33. Tagging an image
- `docker build -t my_docker_id/proj_name:version .`
  - Do not use `docker build .` anymore (2026)
  - Ex: `docker build -t myImage/openmpi:latest .`

### 34. Manual Image Generation with Docker Commit
- Creating an image using CLI, without Dockerfile
```bash
$ docker run -it ubuntu:24.04 sh
Unable to find image 'ubuntu:24.04' locally
24.04: Pulling from library/ubuntu
...
# apt-get update && apt-get install -y --no-install-recommends redis
...
### Open another terminal
$ docker ps 
CONTAINER ID   IMAGE          COMMAND   CREATED              STATUS              PORTS     NAMES
d1304ecf5654   ubuntu:24.04   "sh"      About a minute ago   Up About a minute             zen_yalow
$ docker commit -c 'CMD ["redis-server"]' d1304ecf5654
sha256:6e0b049362a6ad6fa52915260f8b9bbe8f0cda5ac7f6f0d2e869e582f5364ab4
```

## Section 4: Making real projects with docker

### 35. Project outline
- Create nodeJS web app
- Create a Dockerfile
- Build image from Dockerfile
- Run image as container
- Connect to web app from a browser

### 36. Node server setup
- mkdir simpleWeb
- cd simpleWeb
- Prepare package.json
```json
{
    "dependencies":{
        "express": "*"
    },
    "scripts": {
        "start": "node index.js"
    }
}
``` 
- Prepare index.js
```js
const express = require('express');
const app = express();
app.get('/',(req,res) => {
    res.send('Hi there');
});
app.listen(8080,()=> {
    console.log('Listening on port 8080');
});
```

### 37. Reminder on BuildKit
- Buildkit will hide away much of its progress which is something the legacy builder did not do.
- To see some output, add `--progress=plain` with docker build command

### 38. A few planned errors
- `npm install` will install all dependencies
- `npm start` will start the server
- We assume that npm is installed already
- Flow
  - Specify a base image: FROM alpine
  - Run some commands to install additional programs: RUN npm install
  - Specify a command to run on container startup: CMD["npm","start"]
- Dockerfile
```dockerfile
# base image
FROM alpine
# Install some dependencies
RUN npm Install
# Default command
CMD ["npm","start"]
```
- Command:
```bash
$ sudo docker build .
Sending build context to Docker daemon  4.096kB
Step 1/3 : FROM alpine
 ---> 9c842ac49a39
Step 2/3 : RUN npm Install
 ---> Running in cf5cb5528037
/bin/sh: npm: not found --------------> how to fix?
The command '/bin/sh -c npm Install' returned a non-zero code: 127
```

### 39. Base image issues
- `/bin/sh: npm: not found` -> because alpine image is very minimal
  - We may select more comprehensive images
  - Or install npm first
- hub.docker.com -> explore -> find base images
- `FROM alpine` -> `FROM node:6.14` : an image with node 6.14
- `FROM alpine` -> `FROM node:alpine` : the most stripped image with node
```bash
$ sudo docker build .
Sending build context to Docker daemon  4.096kB
Step 1/3 : FROM node:alpine
 ---> d1b0127ae8b2
Step 2/3 : RUN npm install
 ---> Running in bf0cf730a622
npm ERR! Tracker "idealTree" already exists

npm ERR! A complete log of this run can be found in:
npm ERR!     /root/.npm/_logs/2022-03-31T23_33_06_189Z-debug-0.log
The command '/bin/sh -c npm install' returned a non-zero code: 1
```
- Now new error message?

### 40. A few missing files
- How to bring local files to a new container?
  - When npm cannot find package.json

### 41. Copying build files
- `COPY ./ ./`
  - First argument is the relative folder from the build context
  - Second argument is the absolute folder in the container
```dockerfile
# base image
FROM node:alpine
# Install some dependencies
COPY ./ ./
RUN npm install
# Default command
CMD ["npm","start"]
```
- `docker build -t mydocker/simpleweb .`
- `docker run mydocker/simpleweb`
  - But still 8080 port is not reachable

### 42. Container port mapping
- Explicit port mapping is necessary for containers
  - Not from Dockerfile but from docker run command
  - `docker run -p A:B image_name`
  - Map the port A of the machine into the port B of the container
- `docker run -p 8080:8080 mydocker/SimpleWeb` then open the localhost:8080 from a web-browser

### 43. Specifying a working directory
- Ref:https://stackoverflow.com/questions/57534295/npm-err-tracker-idealtree-already-exists-while-creating-the-docker-image-for
```dockerfile
# base image
FROM node:alpine
WORKDIR /usr/app
# Install some dependencies
COPY ./ ./
RUN npm install
# Default command
CMD ["npm","start"]
```
- Command
```bash
$ sudo docker build -t mydocker/simpleweb .
Sending build context to Docker daemon  4.096kB
Step 1/5 : FROM node:alpine
 ---> d1b0127ae8b2
Step 2/5 : WORKDIR /usr/app
 ---> Using cache
 ---> 157e5064d949
Step 3/5 : COPY ./ ./
 ---> Using cache
 ---> 9bffbe410060
Step 4/5 : RUN npm install
 ---> Using cache
 ---> 2943ce2dfe79
Step 5/5 : CMD ["npm","start"]
 ---> Using cache
 ---> cc9bddf4f990
Successfully built cc9bddf4f990
Successfully tagged mydocker/simpleweb:latest
hpjeon@hakune:~/hw/class/udemy_docker/simple_web$ sudo docker run -p 8080:8080 mydocker/simpleweb
> start
> node index.js
Listening on port 8080
```
- Open another terminal and run:
```bash
$ sudo docker ps
[sudo] password for hpjeon: 
CONTAINER ID        IMAGE                COMMAND                  CREATED             STATUS              PORTS                    NAMES
a6333aba6d01        mydocker/simpleweb   "docker-entrypoint.s…"   11 seconds ago      Up 9 seconds        0.0.0.0:8080->8080/tcp   peaceful_matsumoto
```
- We can attach to the existing container
```bash
$ sudo docker exec -it a6333aba6d01 sh
/usr/app # pwd
/usr/app
```

### 44. Unnecessary rebuilds
- How to update index.js for the simpleweb container
- Need to rebuild the image
  - But we may skip npm install as it is already done and not affected by index.js

### 45. Minimizing cache busting and rebuilds
- Update Dockerfile in the following order
- Segment the dependency
```bash
# base image
FROM node:alpine
WORKDIR /usr/app
# Install some dependencies
COPY ./package.json ./
RUN npm install
COPY ./ ./
# Default command
CMD ["npm","start"]
```
- Docker build will check dependency and can use cache, instead of npm install from scratch
```bash
$ sudo docker build -t mydocker/simpleweb .
Sending build context to Docker daemon  4.096kB
Step 1/6 : FROM node:alpine
 ---> d1b0127ae8b2
Step 2/6 : WORKDIR /usr/app
 ---> Using cache <-------- cached
 ---> 157e5064d949
Step 3/6 : COPY ./package.json ./
 ---> Using cache <-------- cached
 ---> 2808334b7189
Step 4/6 : RUN npm install
 ---> Using cache <-------- cached
 ---> 9afb8e790c63
Step 5/6 : COPY ./ ./
 ---> 523cad0f4a7a <-------- this is from scratch
Step 6/6 : CMD ["npm","start"]
 ---> Running in 7b0616e12fcb
Removing intermediate container 7b0616e12fcb
 ---> ff704b1a096c
Successfully built ff704b1a096c
Successfully tagged mydocker/simpleweb:latest
```
- Therefore, move the frequently changing items into the bottom of Dockerfile:
```dockerfile
FROM python
WORKDIR /app
ADD ./requirements.txt ./
RUN pip install -r requirements.txt
ADD ./main.py ./
CMD ["python", "main.py"]
```
  - If requirements.txt doesn't change but main.py is updated often, rebuilding image may recycle through cache, saving build time

## Section 5: Docker compose with multiple local containers

### 46. App overview
- Web sever showing the number of visitors
- Needs 
  - webserver
  - Node app to show interface
  - Redis server recording visitors
- A single container having node app and Redis
  - For multiple web servers, we better split node app and Redis server
- So many node app containers with one Redis server
- We practice one container of node and another container of Redis

### 47. App server stater code
- package.json
```json
{
    "dependencies": {
        "express": "*",
        "redis":"2.8.0"
    },
    "scripts": {
        "start": "node index.js"
    }
}
```
- index.js
```js
const express = require('express');
const redis = require('redis');
const app = express();
const client = redis.createClient();
client.set('visits',0)
app.get('/', (req,res) => {
    client.get('visits', (err,visits)=> {
        res.send('Number of visits is ' + visits);
        client.set('visits', parseInt(visits)+1);
    });
});
app.listen(8081, ()=> {
    console.log('Listening on port 8081');
})
```

### 48. Assembling a Dockerfile
```bash
FROM node:alpine
WORKDIR '/app'
COPY package.json .
RUN npm install
COPY . .
CMD ["npm","start"]
```
- Command:
```bash
$ sudo docker build -t mydocker/visits:latest .
Sending build context to Docker daemon  4.096kB
Step 1/6 : FROM node:alpine
 ---> d1b0127ae8b2
Step 2/6 : WORKDIR '/app'
 ---> Using cache
 ---> d6f966897ab6
Step 3/6 : COPY package.json .
 ---> Using cache
 ---> 6e904874b0c8
Step 4/6 : RUN npm install
 ---> Using cache
 ---> f4ed38094d86
Step 5/6 : COPY . .
 ---> Using cache
 ---> d83f8c473b45
Step 6/6 : CMD ["npm","start"]
 ---> Using cache
 ---> 86852eeb2d11
Successfully built 86852eeb2d11
Successfully tagged mydocker/visits:latest
```

### 49. Introducing Docker Compose
- Trial command
```bash
$ sudo docker run mydocker/visits
> start
> node index.js
Listening on port 8081
node:events:505
      throw er; // Unhandled 'error' event
      ^
Error: connect ECONNREFUSED 127.0.0.1:6379
    at TCPConnectWrap.afterConnect [as oncomplete] (node:net:1187:16)
```
- Error as there is no redis
- Let's run redis image
```bash
$ sudo docker run redis
Unable to find image 'redis:latest' locally
latest: Pulling from library/redis
```
- Open another terminal and run mydocker/visits
- Still fails. Why?
- There is no automatic communication b/w different images
  - How to couple them?
  - Use Docker CLI: not recommended though due to complexity
  - Use Docker Compose
- Docker compose
  - Separate CLI from Docker
  - Can start up multiple docker containers
  - Automates complex commands

### 50. Docker compose files
- Prepare docker-compose.yml
```yml
version: '3'
services: 
  redis-server:  # this name will be used in index.js
    image: 'redis' # we use an image from docker hub
  node-app:
    build: .  # we build new image from the current folder
    ports:
      - "8081:8081"
```

### 51. Networking with Docker compose
- We don't need to update port b/w containers
  - Configure redis-node connection in the index.js
```js
const express = require('express');
const redis = require('redis');
const app = express();
const client = redis.createClient({
    host: 'redis-server',  //--> this is the name from docker-compose.yml
    port: 6379
});
client.set('visits',0)
app.get('/', (req,res) => {
    client.get('visits', (err,visits)=> {
        res.send('Number of visits is ' + visits);
        client.set('visits', parseInt(visits)+1);
    });
});
app.listen(8081, ()=> {
    console.log('Listening on port 8081');
})
```    

### 52. Docker compose commands
- `docker run image` -> `docker-compose up`
- `docker build . ; docker run image` -> `docker-compose up --build`
- Command
```bash
$ sudo docker-compose up
Creating network "visits_default" with the default driver
Building node-app
Step 1/6 : FROM node:alpine
 ---> d1b0127ae8b2
Step 2/6 : WORKDIR '/app'
 ---> Using cache
 ---> d6f966897ab6
Step 3/6 : COPY package.json .
 ---> 46647ab0a49c
Step 4/6 : RUN npm install
 ---> Running in 242fe31ccb9e
...
redis-server_1  | 1:M 01 Apr 2022 17:47:26.236 * Ready to accept connections
visits_node-app_1 exited with code 1
```
- Open localhost:8081 from a web-browser
- ~~When old index.js keeps appearing, run `sudo docker system prune -a`~~
- To update index.js, run `sudo docker-compose up --build`

### 53. Stopping Docker compose containers
- Running docker compose
  - `sudo docker-compose up`
  - `sudo docker-compose up -d` running as background
- Stopping docker compose
  - `sudo docker-compose down`

### 54. Container maintenance with compose
- Make a container crash
```js
const express = require('express');
const redis = require('redis');
const app = express();
const process = require('process');
const client = redis.createClient({
    host: 'redis-server',
    port: 6379
});
client.set('visits',0)
app.get('/', (req,res) => {
    process.exit(0); <---- make the server crash
    client.get('visits', (err,visits)=> {
        res.send('Number of visits is ' + visits);
        client.set('visits', parseInt(visits)+1);
    });
});
app.listen(8081, ()=> {
    console.log('Listening on port 8081');
})
```
- Command:
```bash
$ sudo docker-compose up --build
Creating network "visits_default" with the default driver
Building node-app
Step 1/6 : FROM node:alpine
 ---> d1b0127ae8b2
...
redis-server_1  | 1:M 01 Apr 2022 18:20:46.024 * Ready to accept connections
visits_node-app_1 exited with code 0 <---- when a browser calls the localhost, it crashes
```
- But docker is still running
```bash
$ sudo docker ps
CONTAINER ID   IMAGE     COMMAND                  CREATED              STATUS              PORTS      NAMES
32e5fdce9245   redis     "docker-entrypoint.s…"   About a minute ago   Up About a minute   6379/tcp   visits_redis-server_1
```
- How to fix?

### 55. Automatic container restarts
- Restart policies
  - "no": Default. Double-quotes are mandatory!!!
      - yaml will understand `no` as `false`
  - always:
  - on-failure: will ignore return 0
  - unless-stopped
- In the docker-compose.yml
```yml
version: '3'
services: 
  redis-server: 
    image: 'redis'
  node-app:
    restart: always <------------ Added
    build: .
    ports:
      - "8081:8081"
```
- Test again
```bash
node-app_1      | Listening on port 8081 
visits_node-app_1 exited with code 0  <---------- crash
node-app_1      | 
node-app_1      | > start  <--------- start again
node-app_1      | > node index.js
node-app_1      | 
node-app_1      | Listening on port 8081
```
- When on-failure and process.exit(0) in the index.js, crash will not restart the container

### 56. Container status with Docker compose
```bash
$ sudo docker-compose ps
        Name                    Command           State           Ports         
--------------------------------------------------------------------------------
visits_node-app_1       docker-entrypoint.sh      Up      0.0.0.0:8081->8081/tcp
                        npm start                         ,:::8081->8081/tcp    
visits_redis-server_1   docker-entrypoint.sh      Up      6379/tcp              
                        redis ...                             
```

### 57. Visits Application Updated for Redis v5+
- Updated index.js
```js
const express = require("express");
const redis = require("redis");
const process = require("process");
 
const app = express();
const client = redis.createClient({
  socket: {
    host: "redis-server",
    port: 6379,
  },
});
 
client.connect();
client.set("visits", 0);
 
app.get("/", async (req, res) => {
  const visits = await client.get("visits");
  res.send("Number of visits " + visits);
  await client.set("visits", parseInt(visits) + 1);
});
 
app.listen(8081, () => {
  console.log("listening on port 8081");
});
```

### Building a new image of nvidia cuda + anaconda3 + cmake + valgrind + gcc on Ubuntu + openmpi
- Nvidia cuda and anaconda3 are from existing images
- gcc is from Ubuntu development OS (nvidia cuda runtime OS image)
- cmake and valgrind are installed using apt-get
- openmpi installed from source
- Steps:
    1. Using nvidia/cuda:13.2.0-runtime-ubuntu24.04 as the base image
        - base for cudart, runtime for NCCL, math libs, cuDNN. devel for runtime + header + dev tools
    2. Then CUDA/GCC are ready
    3. Install cmake and valgrind using apt-get
    4. Install openmpi from source. This will need gdr-copy and ucx as well
    5. Add continuumio/anaconda3:latest into the new image, using multi-stage build
    6. Create a new image    
- Docker-compose is not recommended as each container stays separated    
- Dockerfile:
```dockerfile
FROM continuumio/anaconda3:latest AS conda_source
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      vim \
      cmake \
      valgrind \
      unzip \
      autoconf \
      automake \
      libtool \
      bash-completion \
      build-essential && \
    rm -rf /var/lib/apt/lists/*
COPY ARCHIVE/* /tmp/
RUN unzip /tmp/gdrcopy-2.7.zip -d /tmp/src && \
    cd /tmp/src/gdrcopy-2.7 &&   \
    make prefix=/opt/gdrcopy_2.7 CUDA=/usr/local/cuda lib exes && \
    make prefix=/opt/gdrcopy_2.7 lib_install exes_install  && \
    ldconfig && \
    rm -rf /tmp/src/gdrcopy-2.7
RUN tar xvf /tmp/ucx-1.23.0.tar.gz -C /tmp/src && \
    cd /tmp/src/ucx-1.23.0 && ./autogen.sh && \
    ./configure --prefix=/opt/ucx_1.23 \
    --with-gdrcopy=/opt/gdrcopy_2.7 --with-verbs=/usr/lib64 \
    --with-cuda=/usr/local/cuda --without-gda && \
    make -j 20 && make install 
RUN tar xvf /tmp/openmpi-5.0.10.tar.gz -C /tmp/src && \
    cd /tmp/src/openmpi-5.0.10 && ./configure \
    --prefix=/opt/openmpi_5.0.10 --with-cuda=/usr/local/cuda \
    --disable-silent-rules --enable-binaries --enable-shared \
    --enable-fast-install --with-devel-headers \
    --with-hwloc=internal \
    --with-platform=contrib/platform/optimized \
    --with-ucx=/opt/ucx_1.23 --enable-mpi1-compatibility \
    CC=gcc CXX=g++ F77=gfortran F90=gfortran && make -j 20 && make install    
# Copy the entire /opt/conda directory from Stage 1
COPY --from=conda_source /opt/conda /opt/conda   
# Add Conda to the system PATH and accept ToS
ENV PATH="/opt/conda/bin:$PATH"
ENV CONDA_PLUGINS_AUTO_ACCEPT_TOS=true
# Initialize conda for bash shells
RUN conda init bash    
WORKDIR /app
SHELL ["/bin/bash", "-c"]
```
- If IB switch is available, add knem/hcoll appropriately into openmpi configuration
- gdrcopy needs to be installed lib and exes only as kernel component is from host (?)
- Build command: `docker build -t devenv/ubuntu:latest .`
- Run command: `docker run -it --mount type=bind,src=/home/myAccount/,dst=/local/myAccount  devenv/ubuntu bash`

## Section 6: Creating a production-grade workflow

### 62. Development workflow
- Develpment -> Testing -> Deployment
  - Repeats

### 63. Flow specifics
- Push to github -> Pull request to Master branch -> Travis CI for testing -> Deployment to AWS

### 64. Docker's purpose
- No docker in workflow

### 65. Project generation
- React app project
- Needs node.js

### 66. Create React App generation
- Upgrade of node.js : https://askubuntu.com/questions/426750/how-can-i-update-my-nodejs-to-the-latest-version
```
sudo npm cache clean -f
sudo npm install -g n
sudo n stable
```

### 67. More on project generation
- npx create-react-app frontend
    - Will take time to download necessary components

### 68. Necessary commands
- cd frontend
- npm run test
    - tests if the app works
- npm run build
    - Will produce build folder
- npm run start
    - A react server and a web browser will open
    - Find the service at localhost:3000

### 69. Creating the Dev Docker file
- Dockerfile.dev: for the development
    - A separate Dockerfile will be made for build 
``` bash
FROM node:16-alpine
WORKDIR '/app'
COPY package.json .
RUN npm install 
COPY . .
CMD ["npm", "run", "start"]
```
- Command: docker build -f Dockerfile.dev .

### 70. Duplicated dependencies
- The above process installs all the dependencies shown in frontend/node_modules folder
    - Delete node_modules folder

### 71. Starting the container
- docker run -p 3000:3000 XXXXX
    - Needs port mapping

### 72. Docker volumes
- How to apply the change of source code to the image immediately
- `docker run -p 3000:3000 -v /app/node_modules -v $(pwd):/app XXXXX`
    - `-v $(pwd):/app` means the mapping of the current folder (pwd) into `/app`
    - `-v /app/node_modules` : there is no node_modules folder at pwd, and we send a message to ignore /app/node_modules folder
- Following error messages:
```
ERROR in EACCES: permission denied, mkdir '/app/node_modules/.cache'
```
- Modify Docker file then re-build/run
```
FROM node:16-alpine
WORKDIR '/app'
COPY package.json .
RUN npm install 
COPY . .
RUN mkdir node_modules/.cache && chmod -R 777 node_modules/.cache
CMD ["npm", "run", "start"]
```
- Now any update of src/App.js is reflected immediately

### 74. Bookmarking Volumes

### 75. Shorthand with Docker Compose
- Injects long CLI argument into Docker Compose file
- docker-compose.yml
```yml
version: '3'
services:
  web:
    build: .
    ports:
      - "3000:3000"
    volumes:
      - /app/node_modules
      - .:/app
```
- sudo docker compose up
    - if `Dockerfile` exists, it will work

### 76. Overriding Dockerfile Selection
- In order choose Dockerfile.dev, modify docker-compose.yml
```yml
version: '3'
services:
  web:
    build:
      context: .
      dockerfile: Dockerfile.dev
    ports:
      - "3000:3000"
    volumes:
      - /app/node_modules
      - .:/app
```
- sudo docker compose up

### 77. Do we need copy?
- Regarding `COPY . .`
- Even though docker-compose.yml will copy from `.:/app` but let's keep it as safe-guard

### 78. Executing tests
- Add npm run test to the container
```
sudo docker run -it c41d4ff69127 npm run test
...
Test Suites: 1 passed, 1 total
Tests:       1 passed, 1 total
Snapshots:   0 total
Time:        3.985 s
Ran all test suites.
```

### 79. Live Updating Tests
- Update of src/App.test.js is not reflected dynamically
- terminal 1: `sudo docker-compose up`
- terminal 2: `sudo docker exec -it 9a5398d1e0ce npm run test`
    - Any change of src/App.test.js is triggered and tested immediately

### 80. Docker Compose for Running tests
- Instead of piggy-baggin as done in 79, we may provide another service in docker-compose.yml
```yml
version: '3'
services:
  web:
    build:
      context: .
      dockerfile: Dockerfile.dev
    ports:
      - "3000:3000"
    volumes:
      - /app/node_modules
      - .:/app
  tests:
    build:
      context: .
      dockerfile: Dockerfile.dev
    volumes:
      - /app/node_modules
      - .:/app
    command: ["npm","run","test"]
```
- `sudo docker-compose up --build`
- This doesn't allow any interactive operation
    - No iteration of tests possible
```    
sudo docker ps
CONTAINER ID   IMAGE            COMMAND                  CREATED         STATUS         PORTS                                       NAMES
fbd14b1211bf   frontend_web     "docker-entrypoint.s…"   4 minutes ago   Up 4 minutes   0.0.0.0:3000->3000/tcp, :::3000->3000/tcp   frontend_web_1
e54a39e9677c   frontend_tests   "docker-entrypoint.s…"   4 minutes ago   Up 3 minutes                                               frontend_tests_1
```
- Displays 2 containers running
- Any change of src/App.test.js is reflected immediately

### 81. Shortcomings of testing
- How to attach a running process inside of a container?
    - No we can't
- So using mulitple services in docker-compose.yml, we will not be able to do interactive operations

### 82. Need for Nginx

### 83. Multi-step Docker builds
- Find nginx image from docker hub
- Multi-phase build
    - Build phase: use node:alpine -> copy the package.json -> install dependencies -> 'npm run build'
    - Run phase: Use nginx -> Copy over the results of 'npm run build' -> start nginx

### 84. Implementing multi-step builds
- Dockerfile
```bash
FROM node:16-alpine as builder
WORKDIR '/app'
COPY package.json .
RUN npm install
COPY . .
RUN npm run build
#
FROM nginx
COPY --from=builder /app/build /usr/share/nginx/html
```

### 85. Running Nginx
```
sudo docker build .
sudo docker run -p 8080:80 ebc8c901e81d
```

## Section 7: Continuous integration and deployment with AWS
- Using Travis CI

## Section 12: Onwards to Kubernetes!

### 177. Why's and what's of Kubernetes
- How to scale up AWS deployment?

### 178. Kubernetes in development and production
- Development environment: minikube
- Production environment
    - Amazon Elastic Container service for Kubernetes (EKS)
    - Google Cloud Kubernetes Engine (GKE)
    - Or in-house
- Minikube
    - A mini cluster in PC
    - Only for local use only. Not for production environment
- kubectl
    - Main controller for Kubernetes
- Local Kubernetes Development
    - Install kubectl: CLI for interacting with master
    - Install VM driver virtualbox: makes VM that will be single node
    - Install minikube: runs a single node on that VM

### Installing minikube and kubectl
- https://phoenixnap.com/kb/install-minikube-on-ubuntu
```bash
sudo apt-get install curl
sudo apt-get install apt-transport-https
sudo apt install virtualbox virtualbox-ext-pack
wget https://storage.googleapis.com/minikube/releases/latest/minikube-linux-amd64
sudo cp minikube-linux-amd64 /usr/local/bin/minikube
sudo chmod 755 /usr/local/bin/minikube
minikube version
curl -LO https://storage.googleapis.com/kubernetes-release/release/`curl -s https://storage.googleapis.com/kubernetes-release/release/stable.txt`/bin/linux/amd64/kubectl
chmod +x ./kubectl 
sudo mv ./kubectl /usr/local/bin/kubectl
kubectl version -o json
```

### 184. Minikube setup on Linux
```bash
$ sudo usermod -aG docker $USER && newgrp docker
$ minikube start
...
Exiting due to DRV_CP_ENDPOINT: failed to get API Server Server URL: failed to lookup ip for ""
💡  Suggestion: 
    Recreate the cluster by running:
    minikube delete --profile=minikube
    minikube start --profile=minikube
$ minikube delete --profile=minikube
$ minikube status --profile=minikube
...
🏄  Done! kubectl is now configured to use "minikube" cluster and "default" namespace by default
$ kubectl version
```

### 185. Mapping existing knowledge
- Get the  multi-client image running on local Kubernetes cluster running as a container
- docker-compose.yaml
    - Services:
        - nginx:
        - worker:
        - client:

### 187. Adding configuration files
- mkdir simplek8s
- cd simplek8s
- Make client-pod.yaml
```yaml
apiVersion: v1
kind: Pod
metadata:
  name: client-pod
  labels:
    component: web
spec:
  containers:
    - name: client
      image: stephengrider/multi-client
      ports:
        - containerPort: 3000        
```
- Make client-node-port.yaml
```yaml
apiVersion: v1
kind: Service
metadata:
  name: client-node-port
spec:
  type: NodePort
  ports:
    - port: 3050
      targetPort: 3000
      nodePort: 31515
  selector:
    component: web
```

### 188. Object types and API versions
- config files are used to create objects
- kind: types of objects
    - StatefulSet
    - ReplicaController
    - Pod: runs a container
    - Service: sets up networking
- apiVersion: scope or limits of objects

### 189. Running containers in Pods
- Minikube start -> VMs running -> Node -> Pod -> nginx container or multiple containers
- Pod: The smallest group to deploy

### 190. Service config file in depth
- Service: sets up networking in a Kubernetes Cluster
    - ClusterIP
    - NodePort: only for development, not for production
    - LoadBalancer
    - Ingress
- In the local computer of development environment
    - web call -> Kubernetes node VM by minikube -> kube-proxy -> Service NodePort -> Pod
- There could be multiple NodePorts
- In client-node-port.yaml,  `selector:    component: web` will map the `metadata:  labels:    component: web` in client-pod.yaml
- Ports:
    - Ref: https://stackoverflow.com/questions/49981601/difference-between-targetport-and-port-in-kubernetes-service-definition
    - port: Port used within the kubernetes pod network, primarily used to exchange requests between pods.
    - targetPort: One or more ports on which a container listens within a pod
    - nodePort: Used primarily to accept consumer request

### 191. Connecting to Running containers
- Feeding a config file to Kubectl: 
    - `kubectl apply -f client-pod.yaml`
    - `kubectl apply -f client-node-port.yaml`
- Prints the status of all running pods
```bash
$ kubectl get pods
NAME         READY   STATUS    RESTARTS   AGE
client-pod   1/1     Running   0          48s
$ kubectl get services
NAME               TYPE        CLUSTER-IP       EXTERNAL-IP   PORT(S)          AGE
client-node-port   NodePort    10.110.103.102   <none>        3050:31515/TCP   46s
kubernetes         ClusterIP   10.96.0.1        <none>        443/TCP          3m59s
```
- localhost:31515 will not work
    - NO localhost!
    - Find ip of the VM: `minikube ip`

### 192. The entire deployment flow
- If we terminate a container using docker command, kubectl will restart it

### 193. Imperative vs Declarative deployments
- Imperative deployment: do exactly these steps
- Declarative deployment: Container setup must look like this
    - More production approach

## Section 13: Maintaining sets of containers with deployments

### 194. Updating existing objects
- How to update existing pod to use the multi-worker image
- Imperative approach
    - Run a command to list out current running pods
    - Run a command to update the current pod to use a new image
- Declarative
    - Update config file which created the pod
    - Send the updated config file to kubectl
    - Q: What happened if a pod is doing certain service at that moment? Will be killed immediately?

### AI would be from state-describing or declarative programming rather than imperative programming

### 195. Declarative Updates in Action
- Issue with docker daemon socket
``` bash
$ docker ps 
Got permission denied while trying to connect to the Docker daemon socket at unix:///var/run/docker.sock: Get "http://%2Fvar%2Frun%2Fdocker.sock/v1.24/containers/json": dial unix /var/run/docker.sock: connect: permission denied
$ ls -alrt /var/run/docker.sock 
srw-rw---- 1 root docker 0 Apr 14 20:03 /var/run/docker.sock
$ sudo chmod 666 /var/run/docker.sock
```
- minikube start --profile=minikube
- kubectl apply -f client-pod.yaml
- kubectl apply -f client-node-port.yaml
- Update client-pod.yaml
    - `multi-client` -> `multi-worker`
- kubectl apply -f client-pod.yaml
- kubectl get pods # check if it is restarted
    - Took > 30 sec
- kubectl describe <object_type> <object_name>
    - kubectl describe pod client-pod

### 196. Limitations in Config updates
- Testing with `containerPort: 9999`
    - This yields error messages
```
$ kubectl apply -f client-pod.yaml
The Pod "client-pod" is invalid: spec: Forbidden: pod updates may not change fields other than `spec.containers[*].image`, `spec.initContainers[*].image`, `spec.activeDeadlineSeconds`, `spec.tolerations` (only additions to existing tolerations) or `spec.terminationGracePeriodSeconds` (allow it to be set to 1 if it was previously negative)
```

### 197. Running Containers with deployments
- Pod config: containers, name, port CANNOT be updated
    - image can be changed
    - Or use deployment object
- Kubernetes object types
    - Pods: Runs one or more containers
        - Individual pods may NOT be used directly in production
    - Services: sets up networking in a K8 cluster
    - Deployment: maintains a set of identical pods, ensuring that they have the correct config and the right number exists
        - Might be used for development and production
        - Has pod template

### 199. Deployment configuration files
- Make client-deployment.yaml
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: client-deployment
spec:
  replicas: 1
  selector:
    matchLabels:
      component: web
  template:
    metadata:
      labels:
        component: web
    spec:
      containers:
        - name: client
          image: stephengrider/multi-client
          ports:
            - containerPort: 3000
```

### 200. Walking through the deployment
- The section of template matches the client-pod.yaml
- replicas: number of pods to run
- matchLabels: a handle to connect with pods (shown in template:) from deployment

### 201. Applying a Deployment
- Remove an object
    - kubectl delete -f <config_file>
```bash
$ kubectl delete -f client-pod.yaml
pod "client-pod" deleted
$ kubectl get pods
No resources found in default namespace.
$ kubectl apply -f client-deployment.yaml 
deployment.apps/client-deployment created
$ kubectl get pods
NAME                                 READY   STATUS              RESTARTS   AGE
client-deployment-7cd4d6d759-2p8f5   0/1     ContainerCreating   0          2s
$ kubectl get deployments
NAME                READY   UP-TO-DATE   AVAILABLE   AGE
client-deployment   1/1     1            1           16s
```

### 202. Why use services?
```bash
$ minikube ip
192.168.49.2
$ kubectl get pods -o wide
NAME                                 READY   STATUS    RESTARTS   AGE     IP           NODE       NOMINATED NODE   READINESS GATES
client-deployment-7cd4d6d759-2p8f5   1/1     Running   0          3m41s   172.17.0.2   minikube   <none>           <none>
```
- Every pod has its own IP inside of minikube
    - This could be changed after reboot/restart
    - Do not hard-code those IPs

### 203. Scaling and Changing deployments
- Adjust replicas as 5
```bash
$ kubectl apply -f client-deployment.yaml 
deployment.apps/client-deployment configured
$ kubectl get pods # immediately
NAME                                 READY   STATUS              RESTARTS        AGE
client-deployment-7cd4d6d759-2p8f5   1/1     Running             1 (5d10h ago)   5d10h
client-deployment-7cd4d6d759-74kk7   0/1     ContainerCreating   0               3s
client-deployment-7cd4d6d759-kfhpr   0/1     ContainerCreating   0               3s
client-deployment-7cd4d6d759-l5pg8   0/1     ContainerCreating   0               3s
client-deployment-7cd4d6d759-qzszr   0/1     ContainerCreating   0               3s
$ kubectl get pods # after ~30sec
NAME                                 READY   STATUS    RESTARTS        AGE
client-deployment-7cd4d6d759-2p8f5   1/1     Running   1 (5d10h ago)   5d10h
client-deployment-7cd4d6d759-74kk7   1/1     Running   0               20s
client-deployment-7cd4d6d759-kfhpr   1/1     Running   0               20s
client-deployment-7cd4d6d759-l5pg8   1/1     Running   0               20s
client-deployment-7cd4d6d759-qzszr   1/1     Running   0            
$ kubectl get deployments
NAME                READY   UP-TO-DATE   AVAILABLE   AGE
client-deployment   5/5     5            5           5d10h
```

### 204. Updating deployment images
- How we can update deployment with new image?
    - How to download the new image and apply the changes into all pods?
- Ex)
    - Change deployment to use multi-client
    - Update the multi-client image, push to Docker hub
    - Get the deployment to recreate pods with the latest version of multi-client

### 205. Rebuilding the client image

### 206. Triggering Deployment updates
- Not an easy task
- client-deployment.yaml cannot use system variable

### 207. Imperatively updating a deployment's image
- When an image is updated in the Docker hub, use a version number
- Use imperative approach, running kubectl and enforcing deployment with the new image
    - kubectl set image <object_type>/<object_name> <container_name> = <new image to use>
    - Ex) `kubectl set image deployment/client-deployment client=stephengrider/muti-client:v5`

### 208. Reminder for Docker Desktop's Kubernetes Users

### 209. Multiple Docker installations

### 210. Reconfiguring Docker CLI
```bash
$ minikube docker-env
export DOCKER_TLS_VERIFY="1"
export DOCKER_HOST="tcp://192.168.49.2:2376"
export DOCKER_CERT_PATH="/home/hpjeon/.minikube/certs"
export MINIKUBE_ACTIVE_DOCKERD="minikube"
```
- Configure VM to use your docker server
    - `eval $(minikube docker-env)`

### 211. Why mess with Docker in the Node?

## Section 14: A multi-container app with Kubernetes

### 212. The path to production
- Traffic -> Ingress -> Cluster IP service (deployment of multi-server pods) -> Cluster IP Service (Deployment of Redis/Postgress pod)
