# CTI Platform Setup Guide (MISP)

This guide explains how to install and run the Cyber Threat Intelligence
(CTI) platform used in this project. The platform is based on **MISP
(Malware Information Sharing Platform)** and deployed using **Docker**
so that all team members can easily run a local instance.

Each team member can follow this guide to deploy their own local
instance for development and experimentation.

------------------------------------------------------------------------

# 1. Prerequisites

Before installing the platform, ensure the following software is
installed.

## Docker Desktop

Download Docker Desktop:

https://www.docker.com/

After installation, verify Docker is working:

    docker --version

If Docker is installed correctly, the terminal will display the Docker
version.

------------------------------------------------------------------------

# 2. Clone the MISP Docker Repository

Clone the official MISP Docker repository from GitHub.

    git clone https://github.com/MISP/misp-docker.git

Move into the project directory:

    cd misp-docker

------------------------------------------------------------------------

# 3. Start the MISP Platform

Run the following command to start the platform:

    docker compose up -d

This command will:

-   Download the required Docker images
-   Start containers for MISP and its database
-   Run the system in the background

The first startup may take several minutes.

To check running containers:

    docker ps

------------------------------------------------------------------------

# 4. Access the Platform

Once the containers are running, open a browser and visit:

    http://localhost:8080

This will open the MISP web interface.

------------------------------------------------------------------------

# 5. Default Login Credentials

Use the following credentials to log in:

    Email: admin@admin.test
    Password: admin

After logging in, it is recommended to change the default password.

------------------------------------------------------------------------

# 6. Verify Successful Deployment

To confirm the platform is working correctly:

1.  Log in to the MISP dashboard
2.  Navigate to **Event Actions**
3.  Create a sample CTI event

Example event:

    Event Name: Test Threat Intelligence Event
    Attribute Type: IP address
    Attribute Value: 192.168.1.100

If the event is created successfully, the platform has been deployed
correctly.

------------------------------------------------------------------------

# 7. Notes for Team Members

For this project, each team member runs a **local instance of MISP** on
their own machine.\
This allows the team to explore CTI data, experiment with feeds, and
test features independently.

In future project stages, the platform may be deployed on a shared
server for collaborative threat intelligence analysis.
