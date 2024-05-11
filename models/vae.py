class VAE(nn.Module):
    def __init__(self, x_dim, h_dim1, h_dim2, z_dim):
        super(VAE, self).__init__()

        ## TODO: Implement __init__
        self.en_lay=nn.Linear(x_dim,h_dim1)
        self.en_lay2=nn.Linear(h_dim1,h_dim2)
        self.fc1=nn.Linear(h_dim2, z_dim)
        self.fc2=nn.Linear(h_dim2,z_dim)
        self.d_layer=nn.Linear(z_dim,h_dim2)
        self.d_layer2=nn.Linear(h_dim2,h_dim1)
        self.out=nn.Linear(h_dim1,x_dim)

        #################

    def encoder(self, x):
        '''
        Maps the inppur to mean and variance.
        '''
        ## TODO: Implement encoder
        # Both outputs should be of shape batch_size x z_dim
        mean=F.relu(self.en_lay(x))
        var=F.relu(self.en_lay2(mean))
        mean_res=self.fc1(var)
        var_res=self.fc2(var)
        return mean_res,var_res
        #################

    def decoder(self, z):
        '''
        Maps the latent code to the reconstructed output.
        '''
        ## TODO: Implement decoder
        # Output should be of shape batch_size x 784
        decode=F.relu(self.d_layer(z))
        decode=F.relu(self.d_layer2(decode))
        res= torch.sigmoid(self.out(decode))
        return res

        #################

    def sample(self, mu, log_var):
        '''
          Sample vectos with mean mu and stanrd deviation sigma using the
          reparametrization trick.
          Sample noise form a standard gaussian and then compute the latent
          vector by adding the mean and multiplying by the standard deviation
        '''
        ## TODO: Implement sample
        std = torch.exp(0.5*log_var)
        eps = torch.randn_like(std)
        return mu + eps * std
        #################

    def forward(self, x):
        ## TODO: Implement forward
        mu, log_var = self.encoder(x.view(-1,784))
        z=self.sample(mu,log_var)
        output=self.decoder(z)
        #################
        return output, mu, log_var

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

# build model
vae = VAE(x_dim=784, h_dim1= 512, h_dim2=256, z_dim=32)
if torch.cuda.is_available():
    vae.to(device)

optimizer = optim.Adam(vae.parameters())
# return reconstruction error + KL divergence losses
def loss_function(recon_x, x, mu, log_var):
    ## TODO: Implement the loss function
    BCE = nn.functional.binary_cross_entropy(recon_x, x.view(-1, 784), reduction='sum')
    KLD = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    return BCE + KLD
def train(model, epochs):
    for epoch in range(1, epochs):
      model.train()
      train_loss = 0
      for batch_idx, (data, _) in enumerate(train_loader):
          data = data.to(device)
          optimizer.zero_grad()

          recon_batch, mu, log_var = model(data)
          loss = loss_function(recon_batch, data.view(-1, 784), mu, log_var)

          loss.backward()
          train_loss += loss.item()
          optimizer.step()

          if batch_idx % 100 == 0:
              print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                  epoch, batch_idx * len(data), len(train_loader.dataset),
                  100. * batch_idx / len(train_loader), loss.item() / len(data)))
      print('====> Epoch: {} Average loss: {:.4f}'.format(epoch, train_loss / len(train_loader.dataset)))
      test(model)

    return model

def test(model):
    model.eval()
    test_loss= 0
    with torch.no_grad():
        for data, _ in test_loader:
            data = data.to(device)
            recon, mu, log_var = model(data)

            # sum up batch loss
            test_loss += loss_function(recon, data.view(-1, 784), mu, log_var).item()

    test_loss /= len(test_loader.dataset)
    print('====> Test set loss: {:.4f}'.format(test_loss))

vae = train(vae, 11)
# visualize the generated samples
def plot_images(images, rows=8, cols=8, figsize=(10, 10)):
    images = images.view(64, 28, 28)
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i].cpu().numpy())
        ax.axis('off')
    plt.tight_layout()
    plt.show()

plot_images(samples)
