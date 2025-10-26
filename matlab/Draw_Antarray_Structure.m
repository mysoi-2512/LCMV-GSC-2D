function Draw_Antarray_Structure...
(M,x,y)

antst=sprintf('%d',M);
figure

grid
axis ij
axis equal

hold on

scatter(x,y,'filled');

title(['Structure of ' antst '-element antenna array'])
xlabel('Wavelength-normalized location (x-direction)')
ylabel('Wavelength-normalized location (y-direction)')
